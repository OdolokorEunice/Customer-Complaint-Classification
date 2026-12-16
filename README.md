# Customer-Complaint-Classification
ComplaintSense: Consumer Complaint Classification
A text classification pipeline that routes customer complaints into one of ten support categories, built for a Kaggle competition as the capstone project of an AI course on language modelling. Performance is measured by macro F1, so every category carries equal weight regardless of its size.
Results
Model
Cross-validated macro F1
TF-IDF + Logistic Regression (baseline) ----- 0.470

MPNet embeddings + Logistic Regression ----- 0.756

Ensemble (TF-IDF + MPNet) ----- 0.756


Held-out private score: 0.759 macro F1, a 61% relative improvement over the TF-IDF baseline. The cross-validated estimate (0.756) closely matched the held-out result, which indicates the validation approach was reliable.
Problem
Support teams triage large volumes of complaints by topic. The task is to assign each complaint to one of ten categories: billing, product_defect, delivery_shipping, refund_return, customer_service, account_access, fraud_unauthorized, warranty_repair, subscription_cancel and general_inquiry.

The dataset is small (380 labelled training complaints, 160 test complaints) and deliberately contains confusable pairs. For example, billing disputes and subscription cancellations both mention words like "charged" and "monthly".
Key finding: hidden duplication in the training data
A standard random train/validation split produced a perfect F1 of 1.0, which was a warning sign rather than a success. Investigation showed that the 380 training rows were template-wrapped variants of only 86 unique complaints (for example, the same complaint prefixed with "Hi support -" or suffixed with "Please advise").

Because variants of the same complaint landed in both the training and validation sets, the model was recognising text it had already seen. To correct this, the notebook:

Normalises text (Unicode NFKC, whitespace) and strips the template wrappers with regular expressions.
Builds a canonical "core" for each complaint and collapses duplicates to the 86 unique complaints.
Checks that no core complaint carries conflicting labels (none do).
Checks overlap between training and test cores (zero overlap), so the model must generalise to unseen complaints.

All reported scores come from this deduplicated setup.
Approach
TF-IDF features: word n-grams (1-2) and character n-grams (3-6), classified with class-weighted logistic regression.
Transformer embeddings: complaints are encoded with the pretrained sentence-transformers/all-mpnet-base-v2 model (used as a frozen feature extractor, not fine-tuned), with normalised embeddings fed to class-weighted logistic regression.
Ensemble: the predicted probabilities of the two models are blended, with the blend weight chosen by cross-validation.
Validation: stratified 3-fold cross-validation, used to tune the regularisation strength C for each model and the ensemble weight.
Tech stack
Python, scikit-learn, PyTorch, Sentence-Transformers, pandas, NumPy
Repository contents
complaintsense-kaggle-competition.ipynb: the full notebook, from data audit to final predictions.
Running the notebook
Open the notebook in Kaggle (or any environment with a GPU for faster embedding).
Attach the competition data, train_complaints.csv and test_complaints.csv.
Run all cells from top to bottom. The notebook writes submission.csv with the columns ComplaintId,Category and runs format checks before saving.

Random seeds are fixed (SEED = 42) for reproducibility.
