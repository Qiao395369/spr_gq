"""Opt-in observations of real training batches. Host I/O stays outside JIT."""
import ast
import csv
import json
import logging
from collections import deque
from datetime import datetime
from pathlib import Path
from uuid import uuid4

import jax
import jax.numpy as jnp
import numpy as np

from vmcnet import physics
from vmcnet.utils.distribute import PMAP_AXIS_NAME


class EnergyCapture:
    def __init__(self, vmc, pmapped):
        if vmc.acc_steps != 1 or vmc.down_sample_num or vmc.optimizer_type != "spring":
            raise ValueError("Diagnostics require SPRING, acc_steps=1 and down_sample_num=0")
        self.pmapped = pmapped
        self.nan_safe = vmc.nan_safe
        self.rows = {}
        self.enabled = True

    def receive(self, device, raw, clipped):
        if self.enabled:
            self.rows[int(device)] = np.stack((raw, clipped))

    def statistics(self, energy, clip):
        evaluate = jax.vmap(jax.vmap(energy, (None, None, 0)), (None, 0, 0))

        def observed(params, atoms, electrons):
            raw = evaluate(params, atoms, electrons)
            result = physics.core.get_clipped_energies_and_stats(raw, clip, self.nan_safe)
            device = jax.lax.axis_index(PMAP_AXIS_NAME) if self.pmapped else 0
            jax.debug.callback(self.receive, device, raw, result[1])
            return result

        return observed


def layer_probe(config, charges, spins):
    from vmcnet.gaoqiao import build, dp, so3_utils as so
    if config.gq.type != "so3" or config.gq.so3_params.readout_mode != "mlp":
        return None
    cfg = build._make_so3_config(config.gq.so3_params.to_dict(), config.dtype)
    types = dp.ManyElectronSystem(charges, spins, config.gq.dp_type).get_part_features()
    dtype = so.feature_dtype(cfg)
    cg = so._cg_table(cfg.lmax, so._backbone_basis(cfg), dtype)
    def rms(v):
        return jnp.sqrt(jnp.mean(jnp.abs(v)**2))
    def probe(p, atoms, x):
        pos = so.combine_particle_positions(x, atoms, dtype=so.config_dtype(cfg))
        rb, y = so._edge_data(pos, cfg)
        tree = p["so3"]
        h = so._initial_features(tree, jnp.asarray(types, dtype), rb, y, cfg)
        result = {}
        conv = [("conv", k, v) for k, v in enumerate(tree["conv_layers"])]
        wbn = [("wbn", k, v) for k, v in enumerate(tree["wbn"])]
        layers = conv + wbn if cfg.backbone_layout == "grouped" else [
            item for pair in zip(conv, wbn) for item in pair]
        for name, k, block in layers:
            before = h
            h = (so._convolution(h, rb, y, cg, block, cfg) if name == "conv"
                 else so._bilinear(h, cg, block, cfg))
            for l, val in h.items():
                label = f"{name}{k+1}_l{l}"
                result[label+"_in"] = rms(before[l])
                result[label+"_out"] = rms(val)
                if name == "wbn":
                    linear = jnp.einsum("oc,icq->ioq", block["self"][str(l)], before[l])
                    result[label+"_bilinear"] = rms(val*jnp.sqrt(2.)-linear-before[l])
        parts = so._mlp_forward_parts(p, x, atoms, types, spins, config.gq.ndet, cfg)
        features = parts["orbital_features"]
        result.update(hidden_min=features.min(), hidden_max=features.max())
        matrix = parts["orbitals"][0]
        sv = jnp.linalg.svd(matrix, compute_uv=False)
        sign, logabs = jnp.linalg.slogdet(matrix)
        weights = jnp.exp(logabs-jnp.max(logabs))
        result.update(det_sign=sign, det_logabs=logabs, sv_ratio=sv[:,-1]/sv[:,0],
                      cancellation=jnp.abs(jnp.sum(sign*weights))/jnp.sum(weights))
        return result
    return jax.jit(probe)


def wrap_training_update(update, capture, config, logdir, start, logpsi, charges, spins, pmapped):
    dense = ast.literal_eval(config.vmc.diagnostics_dense_range) if config.vmc.diagnostics_dense_range else ()
    if dense and (not isinstance(dense, (tuple, list)) or len(dense) != 2 or
                  any(type(i) != int for i in dense) or not 1 <= dense[0] <= dense[1]):
        raise ValueError("diagnostics_dense_range expects '(first,last)', inclusive, one-based")
    run = Path(logdir)/"diagnostics"/(datetime.now().strftime("%Y%m%d-%H%M%S")+"-"+uuid4().hex[:8])
    if jax.process_count() > 1:
        run = run / f"process_{jax.process_index()}"
    (run/"energies").mkdir(parents=True)
    (run/"events").mkdir()
    (run/"metadata.json").write_text(json.dumps(dict(config=config.to_dict(), start_epoch=start,
        axis_order=["raw_or_clipped","device","configuration","chain"], process=jax.process_index(),
        first_step=start+1), default=str, indent=2))
    logging.info("VMC diagnostics: %s", run)
    probe = layer_probe(config, charges, spins) if config.wfn_type == "gaoqiao" else None
    kinetic = physics.kinetic.create_laplacian_kinetic_energy_new(logpsi, config.vmc.fwdlap_inner_size)
    potentials = [physics.potential.create_electron_ion_coulomb_potential(charges, softening_term=config.problem.ei_softening),
                  physics.potential.create_electron_electron_coulomb_potential(softening_term=config.problem.ee_softening),
                  physics.potential.create_ion_ion_coulomb_potential(charges)]
    @jax.jit
    def terms(p, a, x):
        return jnp.stack([fn(p,a,x) for fn in [kinetic]+potentials])
    @jax.jit
    def grad2(p,a,x):
        return jnp.sum(jax.grad(logpsi, argnums=2)(p,a,x)**2)
    @jax.jit
    def update_norm(old,new):
        return jnp.sqrt(sum(jnp.sum(jnp.abs(a-b)**2) for a,b in zip(
            jax.tree_util.tree_leaves(old),jax.tree_util.tree_leaves(new))))
    step = start
    history = deque(maxlen=50)
    active = False
    peak = 0.
    previous = None
    def record(old, new, data):
        nonlocal step, previous, active, peak
        step += 1
        jax.effects_barrier()
        ids = sorted(capture.rows)
        if len(ids) != (jax.local_device_count() if pmapped else 1):
            raise RuntimeError("Missing diagnostic energy shard")
        values = np.stack([capture.rows[i] for i in ids], axis=1)
        capture.rows.clear()
        # One complete np.save record per step; at most 100 records per file.
        block = start+1+100*((step-start-1)//100)
        with (run/"energies"/f"{block:09d}.npyseq").open("ab") as f:
            np.save(f,values,allow_pickle=False)
        raw, clipped = values.reshape(2,-1)
        valid = np.flatnonzero(np.isfinite(raw))
        ordered = valid[np.argsort(raw[valid])]
        mid = ordered[len(ordered)//2:len(ordered)//2+1]
        v = raw[ordered].astype(float)
        quant = np.percentile(v,[0,1,50,99,100]) if len(v) else np.full(5,np.nan)
        lo,p01,med,p99,hi = quant
        mean = v.mean() if len(v) else np.nan
        finite_clip = clipped[np.isfinite(clipped)]
        cm = np.mean(finite_clip,dtype=float) if len(finite_clip) else np.nan
        mad = np.median(np.abs(v-med)) if len(v) else 0.
        reasons = []
        if len(v)!=len(raw) or len(finite_clip)!=len(raw): reasons.append("nonfinite")
        tail = max(abs(hi-med),abs(lo-med))
        if tail > max(10., 30*mad): reasons.append("tail")
        if abs(mean-cm)>max(.1,5*mad/np.sqrt(max(1,len(v)))): reasons.append("clip_gap")
        if history:
            center = np.median(history)
            if abs(med-center)>max(2.,10*np.median(np.abs(np.asarray(history)-center))):
                reasons.append("median_jump")
        if np.isfinite(med): history.append(med)
        score = max(np.nan_to_num(tail),abs(np.nan_to_num(mean-cm)))
        detailed = (step-start<=20 or step%100==0 or (dense and dense[0]<=step<=dense[1])
                    or bool(reasons)!=active or (reasons and score>max(1.,2*peak)))
        if not reasons and active: event = "recovery"
        else: event = "+".join(reasons)
        peak = max(score,peak) if reasons else 0.
        active = bool(reasons)
        fields = dict(step=step,mean=mean,clipped_mean=cm,min=lo,p01=p01,median=med,p99=p99,max=hi,
                      nonfinite=len(raw)-len(v),clip_fraction=np.mean(raw!=clipped),
                      low3_shift=np.sum(v[:3]-med)/len(raw), high3_shift=np.sum(v[-3:]-med)/len(raw),
                      event=event,detail=int(bool(detailed)))
        with (run/"summary.csv").open("a",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=fields)
            if step==start+1: writer.writeheader()
            writer.writerow(fields)
        if detailed:
            indices=np.unique(np.r_[ordered[:3],ordered[-3:],mid,np.flatnonzero(~np.isfinite(raw))[:1]])
            records=[]
            def replica(p,d):
                return jax.tree_util.tree_map(lambda t:t[d],p) if pmapped else p
            for idx in indices:
                d,w,b=np.unravel_index(idx,values.shape[1:])
                a=data["atoms_position"][d,w] if pmapped else data["atoms_position"][w]
                positions=data["walker_data"]["elec_position"]
                x=positions[d,w,b] if pmapped else positions[w,b]
                p=replica(old,d)
                t=terms(p,a,x)
                g2=grad2(p,a,x)
                delta=x.reshape((-1,3))
                ee=jnp.linalg.norm(delta[:,None]-delta[None,:],axis=-1)
                row=dict(chain_id=idx,device=ids[d],configuration=w,chain=b,atoms=a,electrons=x,
                         raw=raw[idx],clipped=clipped[idx],terms=t,grad2=g2,lap_log=-2*t[0]-g2,
                         min_ee=jnp.min(jnp.where(jnp.eye(len(delta),dtype=bool),jnp.inf,ee)),
                         min_ei=jnp.min(jnp.linalg.norm(delta[:,None]-a[None,:],axis=-1)),
                         energy_after=terms(replica(new,d),a,x).sum(),
                         energy_previous=(terms(replica(previous,d),a,x).sum() if previous is not None else np.nan))
                if probe: row.update(probe(p,a,x))
                records.append(row)
            arrays={k:np.stack([np.asarray(r[k]) for r in records]) for k in records[0]}
            np.savez(run/"events"/f"{step:09d}.npz",**arrays,
                     update_norm=np.asarray(update_norm(replica(old,0),replica(new,0))))
        previous=old

    def with_diagnostics(key,params,state,data,grad):
        result=update(key,params,state,data,grad)
        if capture.enabled:
            try:
                record(params,result[0],data)
            except Exception:
                logging.exception("Disabling VMC diagnostics at step %d; training continues",step)
                capture.enabled=False
                capture.rows.clear()
        return result
    return with_diagnostics
