# Ticket Classifier: Traditional ML vs Zero-Shot and Few-Shot LLMs

## 1. Project Overview

This project compares three approaches for classifying customer support tickets into predefined categories:

1. **Traditional Machine Learning:** TF-IDF with Logistic Regression.
2. **Zero-Shot LLM Classification:** A Large Language Model (LLM) classifies a ticket using category definitions without being given labelled ticket examples.
3. **Few-Shot LLM Classification:** The same LLM receives category definitions and labelled examples from the training dataset before classifying a new ticket.

The objective is to evaluate classification quality, invalid outputs, latency, and estimated inference cost, and to determine which approach is most suitable for a support team handling a high volume of tickets.

## 2. Classification Categories

The classifier predicts one of the following 11 categories:

| Category     | Description 
| ACCOUNT      | Customer account-related issues 
| CANCEL       | Cancellation requests 
| CONTACT      | Contact-related enquiries 
| DELIVERY     | Delivery-related requests 
| FEEDBACK     | Customer feedback and complaints 
| INVOICE      | Invoice-related issues 
| ORDER        | Order and purchase-related requests 
| PAYMENT      | Payment and transaction issues 
| REFUND       | Refund-related requests 
| SHIPPING     | Shipping-related enquiries 
| SUBSCRIPTION | Subscription-related issues 

The target variable is `label`.


## 3. Approach 1: TF-IDF + Logistic Regression

The traditional ML approach uses a Scikit-learn Pipeline consisting of:

- `TfidfVectorizer`
- `LogisticRegression`

TF-IDF converts ticket text into numerical features based on the importance of words in the dataset. Logistic Regression learns the relationship between these features and the ticket categories.

### Configuration experiments

Three configurations were evaluated:

| Configuration                 | N-gram range  | Sublinear TF |

| Word unigram                  | (1, 1)        |        False |
| Word bigram                   | (1, 2)        |        False |
| Word bigram with sublinear TF | (1, 2)        |         True |

The validation results were:

| Configuration                 | Validation Accuracy | Validation Macro F1 |
| Word unigram                  |              99.70% |              0.9971 |
| Word bigram                   |              99.65% |              0.9967 |
| Word bigram with sublinear TF |              99.65% |              0.9967 |

The selected configuration was **word unigram**, based on validation macro F1.

The final model was trained using the training dataset and saved as:

`artifacts/best_baseline.joblib`

## 4. Approach 2: Zero-Shot LLM Classification

The zero-shot approach uses the OpenRouter API with the model:
openai/gpt-6.2-sol

The LLM receives the available ticket categories, their definitions, and the customer support ticket to classify.

No labelled ticket examples are provided in the zero-shot prompt.

The model's response is extracted and validated against the list of 11 allowed categories. Responses that do not match a valid category are counted as invalid predictions.

The OpenRouter API connection is implemented separately in src/app/llm.py and reused by both zero-shot and few-shot classification.

## 5. Approach 3: Few-Shot LLM Classification

The few-shot approach uses the same OpenRouter model:
openai/gpt-6.2-sol

Unlike zero-shot classification, the few-shot prompt includes labelled examples selected from train.csv.
A total of 33 labelled examples are used, with three examples for each of the 11 categories.

The selected examples are reused when classifying the test tickets. The model uses these examples as contextual guidance to classify new tickets.
This is an example of in-context learning; the model's underlying weights are not fine-tuned or updated.
The same evaluation dataset is used to compare the zero-shot and few-shot approaches.


## 6. Results

### 6.1 Comparison on the shared test sample

All three approaches were evaluated on the same  rows of `test_llm.csv`.

| Approach                      | Accuracy | Macro F1 | Invalid Outputs  | Cost per 1,000 Tickets 
| TF-IDF + Logistic Regression  | 99.60%   | 0.9967	  |                0 |  0
| Zero-shot LLM                 | 83.80%   | 0.8090   |                0 |  Approximately $0.91 
| Few-shot LLM                  | 97.20%   | 0.9683	  |                0 |  Approximately $2.25

## 7. Error Analysis

Error analysis was performed using the incorrect predictions from each approach.
The analysis focuses on recurring category-confusion patterns and invalid LLM responses.

|Approach	                    |Total Tickets	|Correct Predictions |Incorrect Predictions	|Invalid Outputs
|TF-IDF + Logistic Regression	|          500	|               498	 |                  2	|             0
|Zero-shot LLM	                |          500	|               419	 |                 81	|             0
|Few-shot LLM	                |          500	|               486	 |                 14	|             0

### TF-IDF + Logistic Regression

| Ticket Example                                           | Actual Category | Predicted Category |
| "i get an error when i try to make a transfer report it" | PAYMENT         | ACCOUNT |


Possible explanation:
The ticket contains a short and ambiguous description. The word "report" and the lack of explicit payment terminology may have caused the classifier to associate the request with a general account issue.

Recommendation:
Add more representative payment-related training examples, especially examples involving transfers, failed transactions, payment reports, and transaction errors. Review the distinction between PAYMENT and ACCOUNT examples.

###  Zero-Shot LLM
Zero-Shot Classification
Ticket Example	                                               Actual Category	Predicted Category
"want assistance to see what shipment methods are there"	          DELIVERY	         SHIPPING
"i want information about the termination of my pro account"	       ACCOUNT	           CANCEL
"I don't know how to track purchase "	                                 ORDER	         SHIPPING
"what do I have to do to file a claim?"	                              FEEDBACK	           REFUND
"i have got to buy several articles"	                                 ORDER	    Invalid Output

Overall reason for the errors: The zero-shot model struggled to distinguish between categories with similar meanings, such as DELIVERY and SHIPPING, ACCOUNT and CANCEL, and ORDER and SHIPPING. It also produced invalid outputs when it could not provide one of the expected category labels, particularly for informal or unusual ticket wording.

Recommendation: Improve the category definitions by clearly explaining the differences between similar labels, include examples of informal wording and common customer expressions in the prompt, and strengthen output instructions to ensure the model returns only one of the 11 valid categories.

###  Few-Shot LLM
Ticket Example	                                                  Actual Category	Predicted Category
"i want information about the termination of my pro account"	          ACCOUNT	            CANCEL
"I don't know how to track purchase "	                                    ORDER	          SHIPPING
"I do not know what to do to earn several of yoru item"	                    ORDER	     Invalid Output
"have a problem with the termination of a  account"         	          ACCOUNT	             CANCEL
"i need assistance checking the ETA of the purchase "	                    ORDER	           DELIVERY

Overall reason for the errors: The few-shot model performed better than the zero-shot model, but some errors remained because the selected examples did not sufficiently distinguish similar categories. In particular, account termination was confused with cancellation, and order tracking was confused with shipping or delivery. Unusual spelling and informal wording also contributed to an invalid output.

Recommendation: Improve the quality and diversity of the labelled examples by including more examples that clearly distinguish ACCOUNT from CANCEL, ORDER from SHIPPING and DELIVERY, and other overlapping categories. Include informal language, spelling variations, and different ways customers express the same request to help the model classify these cases more accurately.


##  Recommendation
I recommend deploying TF-IDF + Logistic Regression as the primary ticket-classification approach for a support team handling 10,000 tickets per day, because it achieved the strongest measured classification results while avoiding per-ticket external LLM API charges.*

### Why the baseline is recommended

1. **Higher classification quality:** It achieved the highest accuracy and macro F1 in the shared comparison.
2. **Fewer incorrect predictions:** It made only one incorrect prediction out of tickets.
3. **No invalid category outputs:** Every prediction mapped to one of the 11 valid categories in the shared comparison.
4. **Lower external API dependency:** It does not require an external LLM API call for every ticket.
5. **Simpler operational management:** The saved scikit-learn model can run locally without managing prompts, LLM token quotas, or response parsing for each prediction.