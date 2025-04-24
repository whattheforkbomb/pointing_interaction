from threading import Thread, Timer
from queue import Queue
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from rich.console import Console

class POISON_PILL:
    """A special object to signal the end of processing."""
    pass

class TrackingVisualiser():
    class PlotThread(Thread):
        def __init__(self, data_queue: Queue, plotter):
            super().__init__()
            self.queue = data_queue
            self.plotter = plotter

        def run(self):
            while True:
                data = self.queue.get()
                if type(data) is POISON_PILL:
                    print("Poison pill received, stopping thread.")
                    self.queue.task_done()
                    break
                # Process the data here
                self.plotter(data[0], data[1])
                self.queue.task_done()

    def __init__(self, raw_data_is_3d: bool):
        self.raw_data_is_3d = raw_data_is_3d
        self.plotThreads = []
        self.raw_data_queue = Queue()
        self.processed_data_queue = Queue()
        self.data = {
            "RAW": None,
            "POSE": None
        }
        # self.raw_data = None
        # self.pose_data = None
        self.updating=True
        self.fig = plt.figure(figsize=(10, 5))
        self.axes = [
            self.fig.add_subplot(121, projection='3d') if self.raw_data_is_3d else self.fig.add_subplot(121), 
            self.fig.add_subplot(122, projection='3d')]
        # self.fig = make_subplots(
        #     rows=1, cols=2,
        #     column_widths=[0.5, 0.5],
        #     row_heights=[1],
        #     specs=[[{"type": ("scatter3d" if raw_data_is_3d else "image")}, {"type": "scatter3d"}]]
        # )
        # if raw_data_is_3d:
        #     self.fig.add_trace(
        #         go.Scatter3d(x=[], y=[], z=[]), row=1, col=1
        #     )
        #     self.raw_plotter = lambda data, timestamp: self.plot_scatter((1, 1), data, timestamp)
        # else:
        #     self.fig.add_trace(
        #         go.Image(z=np.zeros((480, 640, 3), dtype=np.uint8)),
        #         row=1, col=1
        #     )
        #     self.raw_plotter = lambda data, timestamp: self.plot_image((1, 1), data, timestamp)
        
        # self.fig.add_trace(
        #     go.Scatter3d(x=[], y=[], z=[]), row=1, col=2
        # )
        # self.pose_plotter = lambda data, timestamp: self.plot_scatter((1, 2), data, timestamp)

        # self.fig.update_layout(
        #     title="Pose and Hand Tracking",
        #     xaxis=dict(range=[0, 640], autorange=False),
        #     yaxis=dict(range=[480, 0], autorange=False),
        #     showlegend=False,
        #     height=480,
        #     width=1280
        # )
        # self.fig = go.FigureWidget(self.fig)

    def update_data(self):
        if self.updating:
            if self.raw_data_is_3d:
                self.plot_scatter(0, self.data.get("RAW", None), 0)
                # self.raw_plotter = lambda data, timestamp: self.plot_scatter((1, 1), data, timestamp)
            else:
                self.plot_image(0, self.data.get("RAW", None), 0)
                # self.raw_plotter = lambda data, timestamp: self.plot_image((1, 1), data, timestamp)
            
            self.plot_scatter(1, self.data.get("POSE", None), 0)

            # self.fig.update_layout(
            #     title="Pose and Hand Tracking",
            #     xaxis=dict(range=[0, 640], autorange=False),
            #     yaxis=dict(range=[480, 0], autorange=False),
            #     showlegend=False,
            #     height=480,
            #     width=1280
            # )
            plt.draw()
            self.ui_timer = Timer(1, self.update_data)
            self.ui_timer.start()
        else:
            print("Stopping update loop...")
            self.ui_timer.cancel()

    def plot_image(self, sub_plot, image, timestamp):
        if image is None:
            return
        self.axes[sub_plot].cla()
        self.axes[sub_plot].imshow(image, aspect='auto')

    def plot_scatter(self, sub_plot, data, timestamp):
        '''Split data into categories (if provided in dataframe) and plot each segment with the provided colour (if provided)'''
        if data is None:
            return
        self.axes[sub_plot].cla()
        if "segment" in data:
            segments = data["segment"].unique()
            for segment in segments:
                segment_data = data.loc[data["segment"] == segment]
                self.axes[sub_plot].plot(
                        xs=segment_data["X"],
                        ys=segment_data["Y"],
                        zs=segment_data["Z"],
                        c=segment_data["colour"][0]
                        # mode='markers',
                        # name=str(segment),
                        # marker=dict(size=5, color=segment_data["colour"]),
                    )
        else:
            self.axes[sub_plot].plot(
                xs=segment_data["X"],
                ys=segment_data["Y"],
                zs=segment_data["Z"],
                # c=segment_data["colour"][0]
                # mode='markers',
                # name=str(segment),
                # marker=dict(size=5, color=segment_data["colour"]),
            )
    
    def put_raw_data(self, data):
        self.raw_data_queue.put(data)
    
    def put_processed_data(self, data):
        self.processed_data_queue.put(data)

    def stop(self):
        print("Stopping Visualiser Threads...")
        self.raw_data_queue.put(POISON_PILL())
        self.processed_data_queue.put(POISON_PILL())
        self.raw_data_queue.join()
        self.processed_data_queue.join()
        self.updating = False
        # self.fig.close()

    def run(self, capture):
        # self.fig.show(config={"displayModeBar": False})
        plt.show(block=False)

        self.plotThreads.append(self.PlotThread(self.raw_data_queue, lambda data, t: self.data.update({"RAW": data.copy()})))
        self.plotThreads.append(self.PlotThread(self.processed_data_queue, lambda data, t: self.data.update({"POSE": data.copy()})))
        for thread in self.plotThreads:
            thread.start()
        # self.update_data()
        capture()
        self.update_data()
        plt.pause(10)
