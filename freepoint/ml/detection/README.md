Model/s to detect when pointing occurs (or is occurring) and to determine the type of pointing being performed.


## Pointing Detection Model
Model to detect that a pointing gesture has occurred. Will be utilising ML techniques, as want to learn from data.
- Long-Short Term Memory (LSTM)
    - Extension of RNN, where each 'cell' provides a cell state (encoding the longer-term knowledge) alongside the hidden state (recent knowledge).
    - Can we enhance with Attention? Basically letting the model decrease the weights of frames with less relevance to the task, like what's used in LMM, NLP, and Image classification / annotation.
- Gated Recurrent Unit (GRU)
    - Similar to LSTM, but without the cell state. These represent long and short-term memory in the same state, determining when the state is updated with different gates. It is simpler, so should be more efficient to train?
- Temporal Convolution Network (TCN)
    - Utilise convolutions over time to extract features. Requires data be provided in a sliding window (my original understanding of LSTMs and such). Typically use dilation (e.g. applying kernel over sparse data, leaving gaps between frames, and use of zero padding) to incorporate more data from prior frames to predict output (with an FCN to classify the output). Doesn't 'remember' old data, can only process data within the provided batch of frames. Could maybe utilise with RNN cells, e.g. do convolutions over data taken from the RNN (or derivatives) outputs?
- Hidden Markov Model (HMM)
- Gesture Segmentation Techniques + Typical Classification
- Probably not RL, at least not at this stage.

## Pointing Behaviour Classification Model
Given we have the encoded gesture, how can we infer the pointing behaviour traits.
- Integrate into detection models as part of output state?
- Decision Trees / Random Forests.
- Bayesian Decision Trees? Can take some user profile information to inform whether a detected class is even likely?
- Support Vector Machines (SVM)
- Clustering \ 
    Previously unsuccessful, but might be able to resolve with better feature engineering
    - Agglomerative
    - K-Means
    - DBSCAN

### Data Balancing
When dealing with classes with vastly different sizes (in our case the different behaviours), any ML models will be skewed towards predicting the larger classes, as this will result in a smaller error (with no information, more likely to be the largest class...)

This can be resolved by composing training and testing sets from samples from each class of the same size. The only issue is we lose usage of the larger classes, or let the model learn from the same behaviours in the smaller classes repeatedly.

## Training
What to keep in mind for optimally training and validating our models.

### Preprocessing
What can be done to the data to get more use from each trial or to ensure each trial is optimised for training.

#### Resampling
In the case of gesture performance, the duration of a gesture may vary, or the sample rate of the tracking technology. If you do not have gesture performed at different speeds, or at different frame-rates, you may wish to resample data (either dropping frames or using a rolling average) to generate *new* data and hopefully allow the model to be time agnostic with respect to recognising gestures. This can also help slightly with over-fitting.

#### Adding Noise
If data is expected to contain noise from the data source (in our case the motion capture), then you could add noise to each of the features (ideally before encoding into the final input features) within the limits expected from the data source (e.g. calibrated accuracy in mm), ideally performed via distribution sampling, likely a Normal distribution in our case with the mean being the recorded value, and the standard deviation being derived from the tracking accuracy.

### Data Balancing
When dealing with classes with vastly different sizes (in our case the different behaviours), any ML models will be skewed towards predicting the larger classes, as this will result in a smaller error (with no information, more likely to be the largest class...)

This can be resolved by composing training and testing sets from samples from each class of the same size. The only issue is we lose usage of the larger classes, or let the model learn from the same behaviours in the smaller classes repeatedly.

### Dropout
A Dropout layer (in the context of NN) *randomly* sets inputs to 0, which can help reduce overfitting due to reliance on specific features (might be particularly relevant for temporal data that could observe dropout or in-accuracy in tracking data).
Can apply to non-NN models

### Validation
Used to evaluate the model structure, rather than specifically the performance. If the performance of the model changes between training and validation iterations, this suggests the model (or features) may be sensitive to participant variability, or suggest the existence of outliers present for given participants.

#### LOOCV
If you expect different participants to interact different (e.g. expression in features may be user dependent), then you remove one (or many) participants from the dataset when training and test against the removed participants.

#### K-Fold Cross Validation
Split the data into K subsets, and train like LOOCV but by dropping one of the subsets each iteration. Ideal when the number of classes per participant may not match (class was not an I.V.)

### Data Split
Typical split of data is between 70:30 and 80:20 (Train:Test). With validation you may then further split the training set with the same proportions to get training and validation sets, unless using cross validation methods that utilise combinations of subsets of the training set..

#### Stratification
When splitting data that has different classes, use stratification to ensure the same ratio of classes is present in each data sub-set. This also applies validation 

## Outstanding Questions
- Utilise cascading models (separate model for each 'thing' we want to detect) or incorporate several outputs into single model (e.g. detect gesture and pose, detect all traits in one model)
- When do we run behaviour classification? \
    Once we confirm pointing is occurring, when do we perform classification?
    - Just for the initial hold-phase frame
    - From the first frame, then computing a rolling average fo the gesture (and encoding it) until we reach a strong enough prediction of pose, 
    - Use an optimal X number of frames (determined from analysis of our data) and using the hold-phase if shorter?
        - Just from the start, or as a rolling window until a threshold is reached?
    - Using a batch of frames or rolling average?
    - Should not wait for hold phase end, as this will not be responsive for some gestures.

    Should have a confidence threshold and wait for it to be exceeded before accepting classification, rather than jumping the gun and taking the first predicted value with the least amount of information, but may make training harder (if not integrating behaviour classification and detection into same model). \
    If needing a level of confidence in behaviour, what do we do if reach end of pointing gesture? Do we just take the soft-max behaviour classes?
    