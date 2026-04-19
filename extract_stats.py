import pandas as pd
import os

# Dataset stats
train = pd.read_csv('dataset/train.csv')
test = pd.read_csv('dataset/test.csv')
print('=== DATASET STATS ===')
print('Train samples:', len(train))
print('Test samples:', len(test))
print('Total samples:', len(train)+len(test))
authors = sorted(train['label'].unique())
print('Authors:', authors)
print('Num authors:', train['label'].nunique())
print()
print('Train distribution:')
print(train['label'].value_counts().to_string())
print()
print('Test distribution:')
print(test['label'].value_counts().to_string())
print()

# Average text length
train['word_count'] = train['text'].apply(lambda x: len(str(x).split()))
print('Avg words per sample:', round(train['word_count'].mean(), 1))
print('Min words per sample:', train['word_count'].min())
print('Max words per sample:', train['word_count'].max())
print()

# Read all classification reports
RUN = 'results/20260419_153407'
models = ['LogisticRegression', 'LinearSVM', 'RandomForest', 'KNN', 'XGBoost']
ngrams = ['Unigram', 'Bigram', 'Trigram']
for m in models:
    for n in ngrams:
        path = os.path.join(RUN, 'report_{}_{}.txt'.format(m, n))
        print('=== {} + {} ==='.format(m, n))
        with open(path, 'r') as f:
            print(f.read())

# Count raw data files per author
data_root = os.path.join('data.zip.POSTaqgging', 'data')
print('=== RAW DATA FILES ===')
for author in sorted(os.listdir(data_root)):
    apath = os.path.join(data_root, author)
    if os.path.isdir(apath):
        files = [f for f in os.listdir(apath) if f.endswith('.txt')]
        print('{}: {} files'.format(author, len(files)))
