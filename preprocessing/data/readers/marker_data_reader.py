import numpy as np
import pandas as pd
from data.readers.study_data import StudyData

class MarkerDataReader(StudyData):
    def __init__(self, file_path, key, header_line_str, header_metadata_extractors, column_filters = None):
        super().__init__(key)
        self.file_path = file_path
        self.column_filters = column_filters
        self.header_metadata_extractors = header_metadata_extractors
        self.header_line_str = header_line_str
        self.metadata = { "FILEPATH": self.file_path }

    def fetch_metadata(self):
        metadata_lines = []
        # print(f"Getting metadata for {self.file_path}")
        with open(self.file_path, 'r') as tsv_file:
            line_num = 0
            while (True):
                line = tsv_file.readline()
                if line == "":
                    print(f"Unable to match header start in file: {self.file_path}")
                    break
                line = line[:-1].split("\t")
                if line[0] == self.header_line_str:
                    self.metadata['headerLineNumber'] = line_num
                    self.metadata['dataStartLineNumber'] = line_num + 1
                    break
                else:
                    line_num += 1
                    metadata_lines.append(line)
        
        for extractor in self.header_metadata_extractors:
            key, extracted_metadata = extractor(metadata_lines)
            self.metadata[key] = extracted_metadata
            
        return self.metadata

    def fetch_data(self):
        data = pd.read_csv(self.file_path, sep="\t", header=0, skiprows=self.metadata["headerLineNumber"]).reset_index(drop=True)
        if self.column_filters is not None:
            self.data = self.column_filters(data).copy()
        else:
            self.data = data
