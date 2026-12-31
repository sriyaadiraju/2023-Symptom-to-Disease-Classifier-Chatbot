# 2023 Symptom to Disease Classifier + Chatbot

Describe how you feel in plain words ("I have a high fever, chills and a bad headache") and the model returns the 3 most likely conditions out of 22. A small chatbot sits on top, with an LLM (via Replicate) writing the reply.

Follow up to my [2023 medical big data class project](https://github.com/sriyaadiraju/2023-Big-Data-Class-Project-for-Med): that one predicted the answer option of medical exam questions, this one goes straight from symptoms to a disease.

## Dataset
[Gretel symptom_to_diagnosis](https://huggingface.co/datasets/gretelai/symptom_to_diagnosis) (Apache 2.0), included in `data/`:
- 1,065 symptom descriptions in natural language, 22 diseases
- 853 train / 212 test (the dataset's own split), about 40 train examples per disease
- Diseases include allergy, arthritis, bronchial asthma, chicken pox, common cold, dengue, diabetes, GERD, hypertension, jaundice, malaria, migraine, pneumonia, psoriasis, typhoid, UTI and more

## Approach
```
symptom text -> TF-IDF (word 1-2 grams, stop words removed) -> classifier -> top 3 diseases + probability
                                                                    |
                                                    chatbot -> LLM on Replicate writes the reply
```
4 classifiers compared with 5 fold cross validation on the train set. The test set is only used for the final numbers.

## Results
| Model | CV accuracy (train) | Test accuracy | Test macro F1 |
|---|---|---|---|
| Naive Bayes | 93.6% | 95.3% | 95.3% |
| **Logistic Regression** | **94.4%** | **95.8%** | **95.7%** |
| Linear SVM | 94.1% | 95.8% | 95.6% |
| Random Forest | 89.5% | 91.5% | 91.2% |

- Linear models do best: TF-IDF gives thousands of sparse features from only ~850 examples, which suits linear models. Random Forest struggles with sparse text.
- Logistic Regression is used in the chatbot: top accuracy and it gives probabilities, so it can show the top 3 and say when it's not sure.
- Most mistakes are between diseases with similar symptoms (dengue vs malaria/typhoid, allergy vs common cold). Full per disease report in `classification_report.txt`, confusion matrix in `confusion_matrix.png`.
- The descriptions are short and fairly clean, so real patient text would be harder than this test set.

## Chatbot
- Shows the top 3 conditions with probabilities
- Asks for more detail when the top match is under 25%
- Urgent phrases (chest pain, can't breathe, ...) skip the model and point to emergency care
- If `REPLICATE_API_TOKEN` is set, Llama 2 7B Instruct on Replicate writes a short friendly reply from the predictions, otherwise a plain reply
- Always reminds the user it is not medical advice

```
You: my skin has red itchy patches with silvery scales on my elbows
Bot: Based on what you described, the closest matches are:
  - psoriasis (73%)
  - fungal infection (5%)
  - chicken pox (4%)
This is an ML demo, not medical advice. Please see a doctor.
```

## How to run
```bash
pip install -r requirements.txt
python train.py        # compares the models, saves model.joblib + results
python chatbot.py      # chat in the terminal

# optional, for the LLM reply
export REPLICATE_API_TOKEN=<your token>
```

## Files
| File | What it does |
|---|---|
| `train.py` | TF-IDF + 4 classifiers, cross validation, test evaluation, saves the model |
| `chatbot.py` | Terminal chatbot (top 3 + Replicate LLM reply) |
| `results.json` | Accuracy / F1 for each model |
| `classification_report.txt` | Precision, recall, F1 per disease |
| `confusion_matrix.png` | Test set confusion matrix |
| `data/` | Train and test sets |
