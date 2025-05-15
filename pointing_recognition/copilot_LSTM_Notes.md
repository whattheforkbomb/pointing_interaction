Your understanding is on the right track, but let me clarify how LSTM networks work in this context:

- **LSTM "cells" and sequence processing:**  
  In PyTorch (and most frameworks), when you define an LSTM layer, you are defining a set of weights (the LSTM parameters). These weights are shared across all time steps in the sequence. There is not a separate LSTM cell for each time step; rather, the same LSTM cell (with the same weights) is applied sequentially to each frame in the window.

- **How a window is processed:**  
  For each window (sequence of frames), the LSTM processes the frames one at a time, passing the hidden state from one frame to the next within that window. This allows the LSTM to learn temporal dependencies within the window.

- **Batching:**  
  When you use a batch of windows, each window in the batch is processed independently, with its own hidden state initialized (usually to zeros) at the start of the window.

- **State reset:**  
  After each window (i.e., after each batch element), the LSTM's hidden state is reset. The LSTM does not retain state between different windows (unless you explicitly code it to do so, which is rare and not recommended for your use case).

- **Learning temporal features:**  
  The LSTM learns temporal patterns within each window. If you want the LSTM to learn dependencies across an entire trial, you would need to feed the whole trial as a single sequence. With sliding windows, it only learns patterns within the window.

**Summary:**  
- There is one set of LSTM weights, shared across all time steps.
- For each window, the LSTM processes the sequence of frames, learning temporal patterns within that window.
- The hidden state is reset for each new window.
- The LSTM does not learn dependencies across windows unless you feed longer sequences.

This is the standard and correct approach for sliding window temporal modeling.

Let me know if you want a diagram or code snippet to illustrate this!