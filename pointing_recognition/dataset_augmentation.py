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
# - Need the main thread to report progress and allow stopping, shift processing to threads which can push to queue to track completion.


# 0. Choose augmentations to perform (register them with identifiers (e.g. how to check if already done))
# 1. Find files (given path)
# 2. Batch Trials (by participant, condition, or count?)
# 3. For each trial, 
#   - load csv
#   - For each augmentation
#       - Check if already done
#       - If not, run through logic for each frame (where applicable)
#   - Once trial is processed, write output CSV.
#   - Track progress by sending message to main thread queue
#       - Write changes to file, to potentially enable a way to skip rerunning trials already processed, in the event of a crash.
#   - Pull meta-data (behaviours, pointing phases, etc), from the `trial_summaries_FINAL.csv`
#       By using this file, we ensure we only take trials we have already processed.
#       - We can track the phases from the durations
#           - Start[beginning]: GESTURE_START_DELAY_MS / 10
#           - Start[end]: Start[beginning] + (INITIAL_BALLISTIC_MS / 10)
#           - End[end]: (Start[beginning] + (GESTURE_MS / 10))
#           - End[beginning]: (End[end] - (TERMINAL_BALLISTIC_MS / 10)
#           - Pointing[beginning]: Start[end]
#           - Pointing[end]: End[end]
#       - We can get the behaviours/traits and either the Pointing frames or the Start - End frames:
#           - GESTURE_ORIENTATION_CLASS, ARM_POSE_CLASS, FINGER_INCORPORATION_CLASS
#       - We can get the condition metadata to add as the file_name (should already be in the file name):
#           - PARTICIPANT, ACC_REQ, FOCUS_REQ, TRIAL_IDX
#           - and target info: TARGET_ROW_NAME, TARGET_COL_NAME, TARGET_NAME, SUB_TARGET_ROW, SUB_TARGET_COL (currently only encoded in external files...)
#       - We should also label the pointing hand (and it's dominance) in each frame (could include in filename instead?):
#           - HAND


