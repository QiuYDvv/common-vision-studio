# Algorithm validation

[简体中文](zh-CN/ALGORITHM_VALIDATION.md)

Automated unit tests prove interface and state-machine behavior; they do not prove
vision accuracy. Accuracy claims require an independent, human-labelled dataset.
Split data by recording session so adjacent frames cannot leak across training,
tuning, validation, and final site acceptance sets.

```bash
common-vision-eval ball annotations/ball.jsonl --output reports/ball.json --strict
common-vision-eval aiming annotations/aiming.jsonl --output reports/aiming.json --strict
common-vision-eval navigation annotations/navigation.jsonl --output reports/navigation.json --strict
common-vision-eval recognition annotations/recognition.jsonl --output reports/recognition.json --strict
```

`--strict` exits with status 2 when a required scenario or threshold fails. Store
dataset revision, device, lens, resolution, exposure, software version, model
checksum, and approval with every report. Synthetic demo output must never be used
as evidence of real-world accuracy or closed-loop safety.
