"""Pure planning functions. No accuracy-dependent stopping."""
from .data import train_steps


def reserve_seconds(obs,tiles):
    # Both EMA models, decoded boxes and CPU NMS / COCO accumulation. Optional S comes last.
    inference = sum(r['eval_s_per_tile'] for r in obs)*tiles
    return max(7200,round(1.65*inference+2400))


def cadence(obs,records):
    # Use slower of probes and two recent measured full updates, including input and saves.
    rates = {}
    for r in obs:
        rates[r['arm']] = r['step_s']
    for arm in rates:
        actual = [r['step_s'] for r in records if r['arm']==arm and r['epoch']>=2]
        if actual:
            rates[arm] = max(rates[arm],sum(actual[-2:])/len(actual[-2:]))
    return rates


def more(remaining,reserve,rates,completed):
    available = remaining-reserve
    extra = 0
    for e in range(completed+1,101):
        cost = 1.22*sum(rates.values())*train_steps(e)+150
        if cost>available:
            break
        available -= cost
        extra += 1
    return extra


def lr_scale(extra,prior):
    # Irreversible cooldown. An extension never restarts the optimizer or learning rate.
    return min(prior,{1:.15,2:.45,3:.75}.get(extra,1.))
