import data.util.c3d_reader as c3d
import numpy as np
from pandas import DataFrame

from data.readers.study_data import StudyData

class MarkerlessDataReader(StudyData):
    def __init__(self, file_path, key, scale = None):
        super().__init__(key)
        self.file_path = file_path
        self.key = key
        self.metadata = {
            "FILEPATH": self.file_path
        }
        self.scale = scale

    def fetch_metadata(self):
        with open(self.file_path, 'rb') as file:
            reader = c3d.Reader(file)
            # print(reader)
            try:
                self.metadata["SEGMENTS"] = [rot.rstrip()[:-4] for rot in reader.get("ROTATION").get('LABELS').string_array]
                self.metadata["LENGTHS"] = { x: y.float_array if len(y.dimensions) > 1 else y.float_value for x, y in reader.get("THEIA3D").param_items() if "LENGTH" in x or "POS" in x }
                self.metadata["HEAD_IDX"] = self.metadata["SEGMENTS"].index("head")
                # self.metadata["FRAMES"] = reader.frame_count
                # print(f"C3D Frames: {self.metadata['FRAMES']}")
            except:
                print(f"Unable to read frames from file: {self.file_path}")
        return self.metadata

    def fetch_data(self):
        columns = ["TIME"] + [label for labels in [[f"{segment} {i}" for i in range(16)] \
                    + [f"{segment} X", f"{segment} Y", f"{segment} Z"] for segment in self.metadata["SEGMENTS"]] for label in labels] \
                    + [f"scalp {axis}" for axis in ["X", "Y", "Z"]] + [f"chin {axis}" for axis in ["X", "Y", "Z"]]
        def format_c3d_data(frame_idx, points, analog, rotations):
            rot_mat_len = rotations.shape[1]-1
            rotation_data_count = (rot_mat_len + 3)
            data = np.zeros(1 + (rotations.shape[0] * rotation_data_count) + 6, np.float32)
            data[0] = frame_idx * (1./100)
            for idx, rotation in enumerate(rotations):
                rot_mat = rotation[:16].reshape(4,4).T
                rotation_offset = (idx * rotation_data_count)
                data[1 + rotation_offset:rotation_offset + rot_mat_len + 1] = rotation[:16]
                position_offset = rotation_offset + rot_mat_len
                world_pos = (rot_mat * np.array([0, 0, 0, 1])).sum(axis=1)[:3]
                data[1 + position_offset:position_offset + 4] = world_pos if self.scale is None else world_pos * self.scale

                if idx == self.metadata["HEAD_IDX"]:
                    scalp_pos = (rot_mat * np.array([0, 0, -10, 1])).sum(axis=1)[:3]
                    data[-6:-3] = scalp_pos if self.scale is None else scalp_pos * 1000
                    chin_pos = (rot_mat * np.array([0, -10, 0, 1])).sum(axis=1)[:3]
                    data[-3:] = chin_pos if self.scale is None else chin_pos * 1000

            return data
        
        with open(self.file_path, 'rb') as file:
            reader = c3d.Reader(file)
            data_start = reader.get("ROTATION").get_uint16("DATA_START")
            reader.get('TRIAL').remove_param("ACTUAL_START_FIELD")
            reader.get('TRIAL').remove_param("ACTUAL_END_FIELD")
            reader.header.data_block = data_start
            generator = (format_c3d_data(frame_idx, points, analog, rotation_mat) for frame_idx, points, analog, rotation_mat in reader.read_frames())
            self.data = DataFrame(generator, columns=columns).reset_index(drop=True)
        return self.data
