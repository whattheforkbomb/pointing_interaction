Probabilistic system for inferring where one is pointing, given evidence (current pointing pose and rays) and information priors (location of interact-able elements, gaze history, recent actions, etc...)

The system should utilise a form of Bayesian reasoning, given pointing pose and system information, to predict the vector with which one is pointing, rather than trying to calculate compensations for ray inaccuracy. A spatially aware system should utilise as much information as it can track to reduce the burden of accuracy on the user to enhance precision of pointing gestures and enable casual pointing interactions.
This will take information to build a PDF over the possible vectors one could be pointing in and effectively take the vector with the maximum likelihood.

## PDF Features
Potential features to utilise in Probabilities Density Functions, for predicting the vector:
- What information should be used to inform the PDF?
    - Element locations
        - Element sizes?
    - Element Activity
        - Interaction Frequency
        - Status Changes (timer going off, video end, etc...)\
        Should this decay?
        - Current interaction (e.g. currently interacting with window, so pointing to window corners to move it likely?)
    - Interaction Intent Metrics?
        - RIDS wrist movement model to infer intent from gesture movement?
        - Gaze behaviour based intent inference (Requires gaze tracking)
    - Gaze Fixation History\
        What is the decay? Need to recompute fixation relative positions as user move (requires depth)\ 
        Also requires gaze tracking...
    - Pointing Pose\ 
        What to encode?\
        Does pose influence what users may be interacting with?\
        Will require training with dropout and ablation to test performance where some body pose is not trackable.
        - Velocity and Acceleration?
        - Pose relative to body
        - gesture class
        - ray direction
        - Head and Ray Alignment
        - Gaze alignment (if tracked)\
            If gazeless, then want to rely more on system information
    - NLP \
        May want to combine with vocal commands to infer the type of interaction or refine the possible elements. \
        Would this be a modifier to the element PDF (e.g. a discount function to filter-out objects) or an additional PDF representing the vectors of filtered-in objects?

Should the system use a cascading approach (e.g. one set of PDFs for determining whether to incorporate hand-rooted vs head-rooted rays, another based on whether the interaction is for direction or interaction (i.e. is the interaction likely to be picking a thing in space or a location that presently has nothing mapped to it, in which case you may want a higher probability for pointing to a place on the floor if directing a roomba or a place on the wall for a projector, etc...))

## Outstanding Questions:
- Would RL make sense for selecting the pointing direction?\
    Learn to select the appropriate vector given relevant pointing information, can then tune the PDFs to specific users and perform online learning (after dealing with tracking and gesture classification?)
- For information that should decay (think of decay in RL sense), what should the decay rates be?
- Are we looking to only use the most-likely vector, or only pick if above a certain threshold and falling-back on ray + compensation if no ray is most likely.
- How do we tune our PDFs?\
    These are likely to be learned in order to determine whether or not to use the cast rays. How important are each of the features?\
    How do we deal with rays pointing in different direction to likely interactions? Can't just do a normalised or weighted sum over different PDFs (e.g. compound prior), will want some ML or analytic techniques to resolve possible disagreements. 
    - Maybe a decaying weight relative to pointing directions (discount function), such that likely vectors in other directions are discounted
- When to make prediction?\
    Should the system take frames of data (which will be used for gesture classification/recognition), or should this use data from just the point of interaction?
- What is the distribution of a single ray?\
    We can calc the ray direction from tracked body points, but there will be some level of noise/error affecting the accuracy of the locations of the points.\
    We also have error/noise in the direction of the computed ray due to in accuracy of the user gesture (+- 1 degree for most accurate rays), so will want a function to represent the probable vector given the computed one. This is where bayesian ML stuff comes in, and what will allow distributions to be 'nudged' w/r/t additional information.
- Can we take motion data (e.g. how smooth is the tracking data, any drop-outs, how steady (if holding), etc...) to inform the distributions of the computed rays?`
- For true bayesian stuff, we want to find the parameter (vector) with the greatest probability given the data observed. For this we reconstruct the probability with reference to the **Likelihood**: probability that we observe the data we do with respect to a given parameter (pointing vector), **Prior**: The probability of a given vector from being observed, and **Evidence**: Probability that we observe the data (e.g. pose, element locations, element status changes) across all possible parameters.
    - **Likelihood**, given a vector - e.g. Given a vector, what is the likelihood that we observe a given pose, or are interacting with something that has not yet been interacted with, or has never been looked at, or has recently had a status change?\
        For example, if something recently has a status change, then a vector towards that element is more likely, while one away from it is less likely. However, as previously mentioned, we may want some form of discount function on top of this, as we wouldn't want a gesture to the right having equal probability to a vector to the left for something that recently changed state. Not sure where this fits with Bayesian logic and PDFs.
    - **Prior** - This is likely a uniform distribution, as any vector may be possible, but maybe this could be based on the interaction space, e.g. given element locations and the room, maybe vectors directly up are less likely, or maybe hand-rooted rays are less likely (as less accurate). Would want to explore whether this should be static, or dependent on data prior to PDF calculations, i.e. a static PDF showing the probability of vectors about the person based on computed values prior to system use (e.g. ceiling less likely, hand rooted less likely, etc), or if this can be adapted online to fit the specific user (e.g. user A more likely to use arm-rooted rays than head-rooted, interaction in given space more likely towards the TV, etc).
    - **Evidence** - Need to double check how to compute, but basically what the probability of a some data being observed. Not presently sure on how to incorporate, e.g. the probability that an element has a status change is dependent on the element and system and may not be informative (unless this is the user learned/specific information, e.g. that user A is more likely to do casual gestures, or gaze-less gestures, etc..)\
        This can be computed as a **conjugate priors**, which looks like an integration over the likelihood and prior for all parameters (vectors).