# Data README

## Dataset
- Name: Sign Language MNIST
- Source: https://www.kaggle.com/datasets/datamunge/sign-language-mnist
- Author on Kaggle: tecperson
- License / usage conditions: CC0: Public Domain (as shown on the Kaggle dataset page)
- Date downloaded: 2026-12-09

## Contents
- sign_mnist_train.csv: 27,455 images (28x28 grayscale), label + 784 pixel columns
- sign_mnist_test.csv: 7,172 images, same format
- Labels: 0-25 = A-Z. J (9) and Z (25) have no examples because they need motion.
  We use 24 letters.

## Known limitations
- No signer IDs, so a signer-independent split is not possible.
- Exact duplicates inside train and between train and test: 0. Near-duplicates not checked yet.
- The benchmark test set is NOT signer-independent.

## Consented recordings
- Stored in data/consented_recordings/ (never committed to git).
- Only recorded with a signed consent form (data/consent_form.md).