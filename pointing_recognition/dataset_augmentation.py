# TODO (Not necessarily in this file, or ideally can do column by column):
# - Targets
#   - Add target positions for each frame (add active target to file name)
#   - Remove old target columns (raw markers)
# - Features
#   - Translate joint coordinates to place torso as 0,0,0 
#        - Normalise relative joint positions by the length of the forearm (e.g. average the forearm length and divide all coords by it. Which arm?).
#   - Calculate Joint Angles for all frames (all joints?)
#   - Calculate Joint Distances for all frames (all joints?)
#   - Calculate Joint Alignments (Plane orientation) for all frames (all joints?)
#   - Calculate the torso vector (normal of plane defined by shoulders and pelvis landmarks) for all frames
#   - Calculate each ray (HFRC, EFRC-C, FRC, IFRC, all normalised by the torso vector) when pointing (NULL if non-pointing), for the pointing hand.
# - Segmentation / Labelling / Predictions
#   - Calculate vector pointing to target for each ray origin, the torso, and the head?
#   - Classes
#       - Label frames with pointing phase (NULL if not pointing)
#       - Label pointing hand for frames where pointing occurs (NULL if not pointing)
#       - Label frames with the pointing poses/behaviours (NULL if not pointing)
#       - Should behaviour / pose / hand labels be assigned to frames for the whole gesture, or just for the hold-phase?
#       - Label frames with the best ray (for each origin: arm, head) in the hold-phase (NULL otherwise)
#       - Label frames with the best ray (overall) in the hold-phase (NULL otherwise)
# - Data Validation and Tidying-up...
#   - What to do with NaNs... Don't want system to learn NaN means pointing (due to poor labelling of non-pointing hand...)
#       - Might need to finish-up labelling non-pointing hands?
#   - Retry some clustering, as some behaviour traits are hard to classify (un-occluded pointing)?

# Logic TODO:
# - Only update missing columns / files (unless explicitly forced)
# - Try to process multiple participants / trials simultaneously
# - Track progress, to allow an auto-resume in the event of a crash for a given participant / batch
# - 