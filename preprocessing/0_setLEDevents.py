import datetime as dt
import math
import pandas as pd

def dt_format(st_str):
    date, time = st_str.split('T')
    hour, min, sec, milli = time.split('.')
    return f"{date}T{hour}:{min}:{sec}.{milli}"

## Focused
led_log_path ='G:/PhD/study_data/CasualPointing/d8695dc2-6ddf-4c79-b353-9a330e825ddd/HIP-FIRE_FOCUSED_INDIVIDUAL_2025-12-11T10.26.59.361.txt'

## Distracted
# led_log_path ='G:/PhD/study_data/CasualPointing/d8695dc2-6ddf-4c79-b353-9a330e825ddd/HIP-FIRE_DISTRACTED_INDIVIDUAL_2025-12-11T10.41.46.722.txt'

led_logs = pd.read_csv(led_log_path, names=["DT", "STATUS", "T1", "T2", "T3", "T4", "T5"])
led_logs = led_logs.loc[(led_logs["STATUS"] == "ON"), :]

## Focused 1
# recording_start = dt.datetime.fromisoformat("2025-12-11T10:26:58.811")

## Focused 2
recording_start = dt.datetime.fromisoformat("2025-12-11T10:31:01.630")

## Distracted 1
# recording_start = dt.datetime.fromisoformat("2025-12-11T10:41:46.166")

led_deltas = led_logs.apply(lambda row: (dt.datetime.fromisoformat(dt_format(row["DT"])) - recording_start).total_seconds(), axis=1)

# print(led_deltas)

for delta in led_deltas:
    shifted_delta = delta
    frame = math.ceil(shifted_delta*100) + 1
    print(f"EVENT\tLED Activated\t{frame}\t{shifted_delta:.5f}")