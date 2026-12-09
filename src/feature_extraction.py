# os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import pandas as pd
from textblob import TextBlob
from gensim import corpora, models
from gensim.utils import simple_preprocess
import readability
# import nltk
import multiprocessing as mp
from utils import get_cpu_cores

import spacy

# Global set in worker
# NLP = None
global NLP
NLP = spacy.load("en_core_web_sm")
def _worker_init():
    """Runs once per worker."""
    global NLP
    import nltk
    # import spacy
    # Make sure punkt exists in workers (quiet + idempotent)
    nltk.download('punkt', quiet=True)
    # Load spaCy pipeline inside the worker (not in parent)
    # NLP = spacy.load("en_core_web_sm")  # keep parser/ner for sents, noun_chunks, ents

def calculate_sentiment(text):
    blob = TextBlob(text)
    return blob.sentiment.polarity, blob.sentiment.subjectivity

def calculate_syntactic_complexity(text):
    doc = NLP(text)
    sentence_lengths = [len(sent) for sent in doc.sents]
    avg_sentence_length = sum(sentence_lengths) / len(sentence_lengths) if sentence_lengths else 0
    return avg_sentence_length

def calculate_lexical_diversity(text):
    tokens = text.split()
    types = set(tokens)
    return len(types) / len(tokens) if tokens else 0

def extract_entities(text):
    doc = NLP(text)
    entities = [(ent.text, ent.label_) for ent in doc.ents]
    return entities

def preprocess_text_for_lda(text):
    return simple_preprocess(text, deacc=True)

def assign_topic_lda(text, dictionary, lda_model):
    bow = dictionary.doc2bow(text)
    topics = lda_model.get_document_topics(bow)
    return sorted(topics, key=lambda x: x[1], reverse=True)[0][0]

def count_question_marks(text): return text.count('?')
def count_exclamation_marks(text): return text.count('!')

def average_word_length(text):
    words = text.split()
    return np.mean([len(w) for w in words]) if words else 0

def unique_word_count(text): return len(set(text.split()))

def sentiment_score_range(text):
    blob = TextBlob(text)
    scores = [sent.sentiment.polarity for sent in blob.sentences]
    return (max(scores) - min(scores)) if scores else 0

def noun_phrase_count(text):
    doc = NLP(text)
    return len(list(doc.noun_chunks))

def verb_phrase_count(text):
    doc = NLP(text)
    verbs = [t for t in doc if t.pos_ == "VERB"]
    return len(verbs)

def named_entity_count(text):
    doc = NLP(text)
    return len(doc.ents)

def passive_voice_count(text):
    doc = NLP(text)
    passive_sentences = 0
    for sent in doc.sents:
        for token in sent:
            if token.dep_ == 'auxpass':
                passive_sentences += 1
                break
    return passive_sentences

def active_voice_count(text):
    doc = NLP(text)
    active_sentences = 0
    for sent in doc.sents:
        active = any(token.dep_ == 'nsubj' and token.head.pos_ == 'VERB' for token in sent)
        if active:
            active_sentences += 1
    return active_sentences

def modal_verbs_count(text):
    doc = NLP(text)
    modals = {'can','could','may','might','must','shall','should','will','would'}
    return sum(1 for token in doc if token.lemma_ in modals)

def conditional_sentences_count(text):
    doc = NLP(text)
    return sum(1 for sent in doc.sents if any(token.lemma_ == 'if' for token in sent))

def sentence_count(text):
    doc = NLP(text)
    return sum(1 for _ in doc.sents)

def average_sentence_length(text):
    doc = NLP(text)
    sentences = list(doc.sents)
    return np.mean([len(s) for s in sentences]) if sentences else 0

def stop_words_count(text):
    doc = NLP(text)
    return sum(1 for token in doc if token.is_stop)

def punctuation_diversity(text):
    doc = NLP(text)
    punctuations = [token.text for token in doc if token.is_punct]
    return len(set(punctuations))

def analyze_text_readability(text):
    result = readability.getmeasures(text)
    flat_result = {}
    for main_key, sub_dict in result.items():
        for sub_key, value in sub_dict.items():
            flat_result[f"{main_key}__{sub_key}"] = value
    return flat_result

def analyze_text_readability_safe(text):
    try:
        return analyze_text_readability(text)
    except Exception as e:
        print(f"Error analyzing readability for text: {text[:50]}... Error: {e}")
        return {}

def analyze_text_readability_worker(chunk, text_col_name):
    return chunk[text_col_name].apply(analyze_text_readability)

def extract_spacy_features(text):
    doc = NLP(text)
    
    sentence_lengths = [len(sent) for sent in doc.sents]
    syntactic_complexity = sum(sentence_lengths) / len(sentence_lengths) if sentence_lengths else 0
    average_sentence_length = np.mean(sentence_lengths) if sentence_lengths else 0
    sentence_count = len(sentence_lengths)
    
    noun_phrase_count = len(list(doc.noun_chunks))
    named_entity_count = len(doc.ents)
    
    verbs = [t for t in doc if t.pos_ == "VERB"]
    verb_phrase_count = len(verbs)
    
    passive_sentences = 0
    active_sentences = 0
    conditional_sentences = 0
    
    for sent in doc.sents:
        is_passive = False
        is_active = False
        is_conditional = False
        for token in sent:
            if token.dep_ == 'auxpass':
                is_passive = True
            if token.dep_ == 'nsubj' and token.head.pos_ == 'VERB':
                is_active = True
            if token.lemma_ == 'if':
                is_conditional = True
                
        if is_passive: passive_sentences += 1
        if is_active: active_sentences += 1
        if is_conditional: conditional_sentences += 1

    modals = {'can','could','may','might','must','shall','should','will','would'}
    modal_count = sum(1 for token in doc if token.lemma_ in modals)
    stop_words = sum(1 for token in doc if token.is_stop)
    punctuation_diversity = len(set(token.text for token in doc if token.is_punct))
    
    return pd.Series({
        'syntactic_complexity': syntactic_complexity,
        'noun_phrase_count': noun_phrase_count,
        'verb_phrase_count': verb_phrase_count,
        'named_entity_count': named_entity_count,
        'passive_voice_count': passive_sentences,
        'active_voice_count': active_sentences,
        'modal_verbs_count': modal_count,
        'conditional_sentences_count': conditional_sentences,
        'sentence_count': sentence_count,
        'average_sentence_length': average_sentence_length,
        'stop_words_count': stop_words,
        'punctuation_diversity': punctuation_diversity
    })

def _apply_basic_text_features(df, text_col_name):
    df[['polarity', 'subjectivity']] = df[text_col_name].apply(lambda x: calculate_sentiment(x)).apply(pd.Series)
    df['lexical_diversity'] = df[text_col_name].apply(calculate_lexical_diversity)
    df['text_length'] = df[text_col_name].apply(len)
    df['question_marks'] = df[text_col_name].apply(count_question_marks)
    df['exclamation_marks'] = df[text_col_name].apply(count_exclamation_marks)
    df['avg_word_length'] = df[text_col_name].apply(average_word_length)
    df['unique_word_count'] = df[text_col_name].apply(unique_word_count)
    df['sentiment_score_range'] = df[text_col_name].apply(sentiment_score_range)
    
    spacy_features = df[text_col_name].apply(extract_spacy_features)
    df = df.join(spacy_features)

    metrics_df = pd.DataFrame(df[text_col_name].apply(analyze_text_readability_safe).tolist())
    metrics_df = metrics_df.reset_index(drop=True)
    df = df.reset_index(drop=True).join(metrics_df)
    return df

def _apply_LDA(df, text_col_name):
    print('Preprocessing text for LDA')
    df['processed_LDA_text'] = df[text_col_name].apply(preprocess_text_for_lda)
    print('Creating a dictionary and corpus for LDA')
    dictionary = corpora.Dictionary(df['processed_LDA_text'])
    dictionary.filter_extremes(no_below=5, no_above=0.5)
    corpus = [dictionary.doc2bow(text) for text in df['processed_LDA_text']]
    print('Training LDA model')
    lda_model = models.LdaMulticore(corpus, num_topics=100, id2word=dictionary, passes=50, chunksize=2000)
    print('Classifying LDA topics')
    df['topic'] = df['processed_LDA_text'].apply(lambda text: assign_topic_lda(text, dictionary, lda_model))
    df.drop(['processed_LDA_text'], axis=1, inplace=True)
    return df

def generic_feature_extraction(df: pd.DataFrame, text_col_name) -> pd.DataFrame:
    df = _apply_basic_text_features(df, text_col_name)
    df = _apply_LDA(df, text_col_name)
    return df

def generic_feature_extraction_chunk(chunk: pd.DataFrame, text_col_name) -> pd.DataFrame:
    try:
        return _apply_basic_text_features(chunk, text_col_name)
    except Exception as e:
        print(f"Error processing chunk: {e}")
        return pd.DataFrame()

def generic_feature_extraction_parallel(df: pd.DataFrame, text_col_name, n_jobs=get_cpu_cores()) -> pd.DataFrame:
    # Split the DataFrame into chunks
    n_jobs = min(get_cpu_cores(), n_jobs)
    chunks = np.array_split(df, n_jobs)

    print(f'Running {n_jobs} jobs to extract basic features on {len(chunks)} chunks of data')
    with mp.Pool(n_jobs, initializer=_worker_init) as pool: # Process each chunk in parallel 
        results = pool.starmap(generic_feature_extraction_chunk, [(chunk, text_col_name) for chunk in chunks])
    # ctx = mp.get_context("forkserver")  
    # with ctx.Pool(n_jobs, initializer=_worker_init) as pool:
    #     results = pool.starmap(generic_feature_extraction_chunk,
    #                             [(chunk, text_col_name) for chunk in chunks])

    result_df = pd.concat(results).reset_index(drop=True)
    result_df.index = df.index  # Restore original indexing

    # LDA step kept disabled
    # result_df = _apply_LDA(result_df, text_col_name)
    return result_df
