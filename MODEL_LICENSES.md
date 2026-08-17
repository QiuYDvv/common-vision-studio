# Model and data licensing

Common Vision Studio source code is licensed under Apache-2.0. Model weights,
datasets, recordings, reference templates, and device calibration files are not
covered by that license unless a separate license is shipped next to the asset.

The public source distribution intentionally contains no model weights or customer
data. Before adding a model, provide its source, checksum, upstream license,
training-data terms, allowed use, and redistribution permission in the model
directory's manifest. Assets without verifiable redistribution permission must
remain outside the repository and be configured through the application data
directory.
