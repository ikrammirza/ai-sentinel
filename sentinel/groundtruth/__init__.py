"""Ground truth for AI Sentinel's behaviour cues (Phase A).

dataset.py   labelled datasets: videos, where they came from, work regions, labelled periods
evaluate.py  runs the behaviour pipeline on a dataset's videos and scores it against the labels

Every video states its source kind: SAMPLE (stock or demo clips), PUBLIC (a public research dataset)
or MANUFACTURING (real footage from the plant). Reports keep them apart and say plainly when no
manufacturing footage was used: results on samples are not a validation on manufacturing work.
"""
