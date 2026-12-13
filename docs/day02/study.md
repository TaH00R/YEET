# Study Notes

## 1. Digital image representation

An image is a multidimensional array of pixel intensities. Color images commonly represent each pixel using three channels.

Studied:

- RGB and BGR channel ordering.
- HSV color space.
- Hue, saturation and value.
- Color conversion.
- Resolution and image coordinates.

HSV can make color-based segmentation easier because it separates hue from brightness and saturation.

## 2. Image segmentation

Segmentation separates pixels into regions based on selected properties.

Implemented threshold-based HSV segmentation to produce binary foreground masks.

Important considerations:

- Threshold boundaries.
- Hue wraparound.
- Background interference.
- Lighting variation.
- False-positive regions.

Color similarity does not necessarily imply object identity.

## 3. Mathematical morphology

Studied binary morphological operations:

- Erosion removes boundary foreground pixels.
- Dilation expands foreground regions.
- Opening performs erosion followed by dilation.
- Closing performs dilation followed by erosion.

These operations help remove noise, close gaps and improve connected regions.

Kernel size affects both noise removal and the preservation of small objects.

## 4. Connected component analysis

Connected components identify groups of neighboring foreground pixels.

Studied:

- Four-connectivity.
- Eight-connectivity.
- Breadth-first search.
- Component labeling.
- Bounding boxes.
- Component area and centroids.

Implemented a custom approach and compared it with OpenCV.

## 5. Geometric features

Extracted geometric information from detected regions:

- Area.
- Perimeter.
- Aspect ratio.
- Circularity.
- Solidity.
- Bounding boxes.
- Centroids.

Circularity:

`4πA / P²`

Solidity:

`object area / convex hull area`

These features help distinguish objects that share similar colors.

## 6. Template matching

Template matching searches for image regions resembling a reference object.

Studied:

- Cross-correlation.
- Normalized cross-correlation.
- Mean-centered correlation.
- Multiscale template matching.
- Masked matching.
- Spatial search restrictions.

Uncentered cosine similarity can produce misleadingly high scores for visually different regions with similar positive pixel intensities.

Mean-centered correlation improves discrimination in some cases but introduces additional computational cost.

## 7. Binary silhouette matching

Converted the slingshot into a binary foreground representation and compared candidate regions using Intersection over Union.

`IoU = intersection / union`

Silhouette matching incorporates both foreground overlap and extra foreground penalties.

The approach is less dependent on background texture than grayscale matching, but similarly colored background objects can still interfere.

## 8. Integral images

An integral image stores cumulative pixel sums.

A rectangular region sum can be calculated using four integral-image values:

`sum = D - B - C + A`

This makes individual rectangular sum queries constant-time after preprocessing.

Used integral images to calculate foreground counts during multiscale silhouette matching.

## 9. Adaptive detection cascades

An adaptive cascade combines algorithms with different computational costs and failure modes.

YEET uses silhouette matching first and masked correlation as a fallback.

Studied:

- Early acceptance.
- Candidate rejection.
- Ambiguity margins.
- Spatial priors.
- Algorithm selection.
- Accuracy-performance trade-offs.

Similarity scores should not be interpreted as calibrated probabilities.

## 10. Evaluation methodology

Created manually annotated slingshot localization data.

Studied:

- Ground truth.
- Euclidean localization error.
- Mean localization error.
- Root mean squared error.
- Maximum error.
- Percentage of Correct Keypoints.
- Rejection rates.
- Median and tail latency.

PCK measures the proportion of predictions within a specified localization tolerance.

Development data used for threshold tuning must be distinguished from independent test data.

## 11. State representation

Structured observations allow an agent to reason about objects rather than individual pixels.

Studied:

- Immutable data models.
- Entity composition.
- Enumerations.
- Partial observability.
- Observation coverage.
- Unknown values.
- Coordinate transformations.
- Frame-local object identities.

A missing detection does not establish that the corresponding object is absent from the environment.

## 12. Coordinate transformations

Studied pixel, normalized and slingshot-relative coordinate systems.

Normalized image coordinates:

`xn = x / width`

`yn = y / height`

Slingshot-relative coordinates:

`xr = (x - xs) / scale`

`yr = (ys - y) / scale`

The relative Y-axis points upward, matching conventional physics coordinates.

These coordinates remain reference-scale pixel units until physical calibration.

## 13. Temporal coherence

Consecutive gameplay frames often share substantial visual information.

Studied:

- Temporal caching.
- Frame differencing.
- Mean absolute difference.
- Local and global signatures.
- Temporal drift.
- Cache invalidation.
- Periodic revalidation.

Mean absolute difference:

`MAD = sum(abs(A - B)) / N`

Comparing against a fixed reference helps prevent gradual visual drift from accumulating unnoticed.

## 14. Serialization and datasets

Studied:

- JSON.
- JSON Lines.
- Schema versioning.
- Serialization and deserialization.
- Round-trip testing.
- Lazy iteration.
- Buffered recording.
- Sequential observation validation.

Structured observations can substantially reduce dataset storage requirements, although they do not preserve all information from the original screenshots.

## Further reading

- Digital Image Processing — Gonzalez and Woods.
- Computer Vision: Algorithms and Applications — Richard Szeliski.
- OpenCV documentation: color conversion, morphology, connected components, template matching and integral images.
- Python documentation: dataclasses, enums, typing, JSON and context managers.

These are recommended references for revisiting today's concepts, not a claim that every reference was read during implementation.

## Next topics

- Kinematics.
- Projectile motion.
- Velocity and acceleration.
- Numerical integration.
- Parameter estimation.
- Least-squares fitting.
- Trajectory calibration.
- Collision detection.
- Shot optimization.