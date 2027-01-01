"""Automatic objects and person-object interactions.

objects.txt     the object names to look for (edit freely)
vocabulary.py   the category of each name and the words for an interaction
detector.py     YOLO-World open-vocabulary detection (COCO fallback)
scene.py        sightings merged over time into numbered objects
interactions.py who has their hands on, holds, sits on or looks at which object, and for how long
watcher.py      ObjectWatcher: ties these together for one camera or video
prepare.py      builds the model for objects.txt ahead of time

Nothing here has been validated on manufacturing-floor footage. The words describe what the body and
the object looked like ("operating the CNC lathe machine"), not which task was done.
"""
