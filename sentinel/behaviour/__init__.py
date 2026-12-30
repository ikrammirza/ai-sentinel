"""Rule-based behaviour cues (Phase B): what a tracked person appears to be doing over a few seconds.

labels.py   the behaviours and how they count for each work profile
regions.py  work regions (machine panel, bench, keyboard...) inside zones
cues.py     cues from one set of body points: head direction, hand at ear, hands in a work region
phone.py    phone detection on a crop around one person, only when the pose suggests a phone
social.py   pairs of people who appear to be talking with each other
monitor.py  BehaviourMonitor: combines the cues over a short window into behaviour periods

The rules have NOT been validated on manufacturing-floor footage. They describe what the body looked
like (hand at the ear, hands at the bench), not output or productivity.
"""
