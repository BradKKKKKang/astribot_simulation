# Fixed penholder layouts

[Episode 00](pi05_sync-id/00.yaml) through [episode 09](pi05_sync-id/09.yaml) correspond to the ten `pi05_sync-id` recordings. The [batch manifest](pi05_sync-id/batch.json) runs them in order.

The 15 cm marker is fitted from its two red ends. The holder is fitted from its outline. Each episode allows 2,000 steps and scores the pen lift and insertion stages. The [annotations](review/annotations.json) identify the source recording, decoded head frame and fitted landmarks for each member.

```bash
python astribot_simulation_integrate.py --config config/experiments/evaluation/penholder_fixed/pi05_sync-id/batch.json --managed-evaluation --check-config
```

In Atlas, select `simulation/penholder_fixed_batch` for all ten layouts. The individual Atlas selectors retain numbering 01–10, corresponding to recording episodes 00–09.
