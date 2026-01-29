Tracking software required for use in a ubicomp setting with tracking via computer vision.

Need to track the user's body to detect pointing poses, ideally both body and hand. However this could be limited by the hardware (e.g. can we guarantee that there will be enough pixels of the hand to track it and extract pose?). We may need to deal with dropout of pose features (e.g. no hand), as such the system for predicting pose and direction may need to handle missing features. Additionally, though MediaPipe will give us depth information, this is relative to a tracked point, as such we will need to then place this in the real world relative to the camera, likely requiring stereo vision (multiple cameras to triangulate based on camera positions), or a form of calibration (pose is specific spot, then take length of skeleton relative to that initial spot to determine distance from the camera?)
Ideally this should also be something general enough that we could develop the recognition and prediction models to be agnostic of tracking tech (e.g. also use in Mixed Reality setting with a HMD).

## Tech
- WebCam
- MediaPipe

Want to run this over the video previously collected.