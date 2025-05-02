# TODO
# - Render location of environment elements (e.g. target positions, world-anchored menus)
#       Don't need to fully render the element, just the point or space it occupies
# - User pose (at least upper body)
# - Render predicted pointing
#   - Support multiple inputs (e.g. can have multiple things rendered together)
#   - Start supporting just rays (read from dataframe), but extend to positions and voxels if developed
#   - Possibly extend with probabilities, e.g. at any given moment show the most probable X representing where the model thinks someone is pointing.
#       - Might want multiple windows from same perspective to show the different ray origins, or filters to choose which to observe.
# - Ability to render additional features in 2D graph (e.g. joint angles, distance, velocity, labels / segments)
# - Data should be available either as real-time or pre-recorded
#   - RT: No playback, always update to latest frame (once previous is rendered, don't mix frames for different information). Show FPS, allow limiting FPS
#   - PR: Provide scrubbing and playback at given FPS


class PointingInteractionVisualiser():

    def update(self):
        if self.frame_generator is None:
            print("No frame generator provided...")
            return
        
        frame = next(self.frame_generator, None)
        if frame is None:
            print("Frame generator has no more output")
            return
        
        # Each section should be a dictionary of different sets of data
        #       Element:  name/id, position (in world) and orientation, size?
        #         Poses:  id/number, skeleton, position of torso in world (probably only going to be the one, but worth expecting multiple)
        #   Predictions:  id/number of person, within which: id/name of prediction, prediction (element ID, vector, voxel)
        elements, poses, predictions = frame
        
