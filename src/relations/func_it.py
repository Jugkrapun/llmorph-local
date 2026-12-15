from llm_runner import run_template_gpt
from file_handler import load_json
from .func_base import FuncIT
import random
from typing import Union, Optional
import importlib
import string
import math
from nltk.tokenize import sent_tokenize, word_tokenize
#from nltk.corpus import wordnet as wn
import nlpaug.augmenter.char as nac
import nlpaug.augmenter.word as naw
import nlpaug.augmenter.sentence as nas
import re
# Custom mr feature
import spacy
from keybert import KeyBERT
from datasets import load_dataset
import json
from pathlib import Path
from sentence_transformers import SentenceTransformer
from sentence_transformers.util import cos_sim
import torch
from transformers import MarianMTModel, MarianTokenizer, AutoTokenizer, AutoModelForSeq2SeqLM
import lemminflect

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

VOCAB_FILE = Path("./src/config/scitldr_keywords.json")
sent_model = SentenceTransformer("sentence-transformers/multi-qa-mpnet-base-dot-v1") # Use specific version of SentenceTransformer
kw_model = KeyBERT(sent_model)
nlp = spacy.load("en_core_web_trf")

def build_vocab():
    dataset_corpus = load_dataset("allenai/scitldr", "Abstract")
    vocab = set()

    for sample in dataset_corpus["train"]:
        text = " ".join(sample["source"])
        keywords = kw_model.extract_keywords(
            text, 
            keyphrase_ngram_range=(1, 2),
            stop_words="english",
            top_n=20,
            use_mmr=True,
            diversity=0.7
        )

        for kw, _ in keywords:
            vocab.add(kw.lower())

    with VOCAB_FILE.open("w", encoding="utf-8") as f:
        json.dump(sorted(vocab), f, indent=2)

    return sorted(vocab)

def load_vocab():
    with VOCAB_FILE.open("r", encoding="utf-8") as f:
        return json.load(f)

if not VOCAB_FILE.exists():
    print("Building keyword vocabulary...")
    vocab = build_vocab()
else:
    print("Existing vocabulary cached found...")
    vocab = load_vocab()


RANDOM_SENTENCES = load_json("./resources/random_sentences.json")
RANDOM_WORDS = load_json("./resources/random_words.json")


# Custom function for nlpaug (ITNlpaug)
def CustomAugTokenizer(text) -> str:
    return [t.text for t in nlp(text)]

def CustomAugReverseTokenizer(tokens) -> str:
    text = ""
    for token in tokens:
        if token in ".,!?;:":
            text += token
        elif token in "('[":
            text += token
        else:
            if text:
                text += " "
            text += token

    return text

class SmartAntonymAug(naw.AntonymAug):
    def skip_aug(self, token_idxes, tokens) -> list:
        ALLOWED = {"JJ", "JJR", "JJS", "RB", "RBR", "RBS"}
        return [
            idx
            for idx in token_idxes
            if tokens[idx][1] in ALLOWED
        ]

class SmartSynonymAug(naw.SynonymAug):
    def skip_aug(self, token_idxes, tokens) -> list:
        ALLOWED = {"JJ", "JJR", "JJS", "RB", "RBR", "RBS"}
        return [
            idx
            for idx in token_idxes
            if tokens[idx][1] in ALLOWED
        ]

# MR list
# 1	Replace characters with random
# 2	Delete characters
# 3	L33t format
# 4	Add characters
# 5	Add spaces
# 6	Swap characters
# 7	Shuffle characters
# 8	Synonym replacement
# 9	Word insertion
# 10	Antonym replacement (output: difference)
# 19	Randomise sentence order
# 25	Replace keywords with random (output: difference)
# 34	Remove keywords (output: difference)
# 49	No change
# 51	Paraphrasing
# 57	Declarative to interrogative sentence
# 77	Generate premise from hypothesis and add to premise
# 78	Generate hypothesis from premise and add to hypothesis
# 79	Generate hypothesis from hypothesis and use as hypothesis (output: not opposite)
# 80	Generate hypothesis from premise and use as premise (output: not opposite)
# 84	Add random sentence
# 102	Capitalisation of all
# 120	Back translate
# 126	Keyboard errors
# 127	Misspell
# 128	OCR errors
# 136	Passive/active voice
# 137	Replace word with another in same category
# 141	Swap symmetric entities
# 142	Swap asymmetric entities (output: opposite relation)
# 149	Singular/plural
# 150	Replace . with !
# 151	Add emphasis words
# 152	Negate (output: difference)
# 154	Capitalise important words
# 155	Tense change

class CleanText():
    """
    Clean a given text to eliminate punctuation and lowering the letter.
    """

    def clean_text(self, text: str) -> str:
        lowercased = text.lower()
        no_punctuation = ''.join(char for char in lowercased if char not in string.punctuation)
        cleaned = ' '.join(no_punctuation.split())
        return cleaned

class ITBase(FuncIT):
    """
    Handling the main transformation with given text.
    """

    def __init__(self, transform_indices=[[0]], multi_input=False):
        self.transform_indices = transform_indices
        self.multi_input = multi_input

    def transform_targeted(self, input: list, n: int, transformation) -> str:
        transform_target = input if self.multi_input else input[n]
        return transformation(transform_target)

    def transform_input(self, input: list, transformation) -> list:
        unique_indices = set(index for sublist in self.transform_indices for index in sublist)

        # get transformed values for each of any specified index
        transformed_values = [None] * len(input)
        for i in unique_indices:
            transformed_values[i] = self.transform_targeted(input, i, transformation)
        
        # generate the follow-up inputs from those transformed values
        output_values = []
        for indices in self.transform_indices:
            output_value = input.copy()
            for i in indices:
                output_value[i] = transformed_values[i]
            output_values.append(output_value)

        return output_values

class SingleInputTransformer(ITBase):
    """
    Transform single input.

    :param list(list) transform_indices: indices of transformation.
    """

    def __init__(self, transform_indices=[[0]], **kwargs):
        super().__init__(transform_indices=transform_indices, **kwargs) # preserve transform_indices if passed

# MR-49
class ITNone(FuncIT):
    """
    No transformation.
    """

    def __init__(self, *args, **kwargs):
        pass

    def input_transformation(self, input: list) -> list:
        return [input]

class GPTRunner():
    """
    Run the llm with given prompt template.
    """

    def run_gpt(self, input, prompt_template, examples=[]) -> str | None:
        if not isinstance(input, list):
            input = [input]
        return run_template_gpt(input, prompt_template, examples)

class ITGPT(ITBase):
    """
    Run llm and transform the given input.

    :param str prompt_template: The template of a prompt.
    :param list examples: The few shot prompting examples.
    :param list(list) transform_indices: Indices of transformation.
    :param bool multi_input: Flag for multiple input.
    """
    
    def __init__(self, prompt_template: str, examples=[], transform_indices=[[0]], multi_input=False):
        super().__init__(transform_indices, multi_input)
        self.prompt_template = prompt_template
        self.examples = examples

    def run_gpt(self, input) -> str | None:
        if not isinstance(input, list):
            input = [input]
        return run_template_gpt(input, self.prompt_template, self.examples)

    def input_transformation(self, input: list) -> str:
        return self.transform_input(input, self.run_gpt)

class ITGPTSentence(ITGPT):
    """
    Transform the given input.
    """

    def sentence_transform(self, input: list) -> str:
        input_sentences = sent_tokenize(input)
        output = [self.run_gpt(sentence) for sentence in input_sentences]
        return ' '.join(output)
    
    def input_transformation(self, input: list) -> str:
        return self.transform_input(input, self.sentence_transform)

class ITGPTConcatInf(ITGPT):
    """
    Concatenate the whole input.
    """

    def input_transformation(self, input: list) -> list:
        output = input.copy()
        transform_target = output if self.multi_input else output[self.transform_indices]
        output[self.transform_indices[0][0]] = output[self.transform_indices[0][0]] + " " + self.run_gpt(transform_target) # hardcoded...
        return [output]

class ITConcat(SingleInputTransformer):
    """
    Concatenate the single input.

    :param str addition: The text that will be concat with.
    :param list(list): The indices of transformation.
    """

    def __init__(self, addition: str, transform_indices=[[0]]):
        super().__init__(transform_indices)
        self.addition = addition

    def concat(self, input_val) -> str:
        return input_val + " " + self.addition

    def input_transformation(self, input: list) -> str:
        return self.transform_input(input, self.concat)

# MR-84
class ITConcatRandomSentence(SingleInputTransformer):
    """
    Concatenate with random sentence.

    :param list(list) transform_indices: The indices of transformation.
    :param int rand_seed: Random seed for random engine.
    """

    def __init__(self, transform_indices=[[0]], rand_seed=42):
        super().__init__(transform_indices)
        self.data = RANDOM_SENTENCES
        self.rand = random.Random(rand_seed)

    def concat_random(self, input_val) -> str:
        random_datum = self.rand.choice(self.data)
        return input_val + " " + random_datum
    
    def input_transformation(self, input: list) -> str:
        return self.transform_input(input, self.concat_random)


class ITPermuteInputs(FuncIT):
    """
    A permutation list of which element to map to where, e.g. [2,0,1]

    :param list permute_to: The target mapped list.
    """

    def __init__(self, permute_to: list):
        self.permute_to = permute_to

    def input_transformation(self, input: list) -> list:
        output = [''] * len(input)
        for val, n in zip(input, self.permute_to):
            output[n] = val
        return [output]

# MR-102
class ITCapitalisation(SingleInputTransformer):
    """
    Captilize the single input.
    """

    def capitalise(self, input_val) -> str:
        return input_val.upper()

    def input_transformation(self, input: list) -> str:
        return self.transform_input(input, self.capitalise)

# MR-150
class ITReplacePeriodWithExclamation(SingleInputTransformer):
    """
    Replace period('.') with exclamation mark('!').
    """

    def replace_period_with_exclamation(self, input_val) -> str:
        new_val = input_val.replace('.', '!')
        if not new_val.endswith('!'):
            new_val += '!'
        return new_val

    def input_transformation(self, input: list) -> str:
        return self.transform_input(input, self.replace_period_with_exclamation)


class SingleInputRandomBase(SingleInputTransformer):
    """
    The core single randomization engine.

    :param list(list) transform_indices: The indices of transformation.
    :param int rand_seed: Random seed for random engine.
    :param float replace_perc: The ratio of transformation with original input. For example, 0.1 -> replace 10% of given input.
    """

    # add replace_perc here, because it was used with a class that not inherit from ObjectRandomBase
    def __init__(self, transform_indices=[[0]], rand_seed=42, replace_perc=0.1, **kwargs): 
        super().__init__(transform_indices)
        self.rand = random.Random(rand_seed)
        self.replace_perc = replace_perc

# MR-19
class ITRandomiseSentenceOrder(SingleInputRandomBase):
    """
    Randomize the order sentences. For example, <I don't need it> -> <it I need don't>
    """

    def randomise_sentences(self, input_val) -> str:
        sentences = sent_tokenize(input_val)
        self.rand.shuffle(sentences)
        return ' '.join(sentences)

    def input_transformation(self, input: list) -> str:
        return self.transform_input(input, self.randomise_sentences)


# base class for character, word and sentence transformations
class ObjectRandomBase(SingleInputRandomBase):
    """
    Base class for character, word and sentence transformations. <CONFIGABLE>

    :param list(list) transform_indices: Indices of transformation.
    :param float replace_perc: The ratio of transformation on given input. For example, 0.1 -> replace 10% of input.
    :param float rand_seed: Random seed for random engine.
    """

    def __init__(self, transform_indices=[[0]], replace_perc=0.1, rand_seed=42):
        super().__init__(
            transform_indices=transform_indices,
            rand_seed=rand_seed,
            replace_perc=replace_perc, # Change original owner of replace_perc to SingleInputRandomBase
        )
    
    def transform_function(self, text) -> str:
        tokens = self.tokenise(text)
        num_mutated = math.ceil((len(tokens) - 1) * self.replace_perc) # don't do all
        ids = self.rand.sample(range(len(tokens)), num_mutated)
        new_text = self.object_transform(ids, tokens)
        return self.join_tokens(new_text)
    
    def tokenise(self, text):
        pass

    def join_tokens(self, tokens):
        pass
    
    def object_transform(self, ids: list, text):
        pass

    def input_transformation(self, input: list) -> str:
        return self.transform_input(input, self.transform_function)


class CharacterRandomBase(ObjectRandomBase):
    """
    Character-level random engine.
    """

    def tokenise(self, text) -> list:
        return list(text)
    
    def join_tokens(self, tokens) -> str:
        return ''.join(tokens)
    
    def transform_function(self, text) -> str:
        # only modifies tokens that are letters
        tokens = self.tokenise(text)
        letter_ids = [i for i, token in enumerate(tokens) if token.isalpha()]
        num_mutated = math.ceil(len(letter_ids) * self.replace_perc)
        ids = self.rand.sample(letter_ids, num_mutated)
        new_text = self.object_transform(ids, tokens)

        return self.join_tokens(new_text)


# MR-1
class ITReplaceCharacters(CharacterRandomBase):
    """
    Character-level random replacement.
    """

    def object_transform(self, ids: list, text: list) -> list:
        for i in ids:
            text[i] = chr(self.rand.randint(97, 122))
        return text

# MR-2
class ITDeleteCharacters(CharacterRandomBase):
    """
    Character-level random deletion.
    """

    def object_transform(self, ids: list, text: list) -> list:
        for i in ids:
            text[i] = ''
        return text

# MR-4
class ITAddCharacters(CharacterRandomBase):
    """
    Character-level random addition.
    """

    def object_transform(self, ids: list, text: list) -> list:
        for i in ids:
            text[i] = text[i] + chr(self.rand.randint(97, 122))
        return text

# MR-3
class ITLeetFormat(CharacterRandomBase):
    """
    Character-level random replace letter with number.
    """

    def object_transform(self, ids: list, text: list) -> list:
        leet_dict = {'a': '4', 'e': '3', 'i': '1', 'o': '0', 't': '7'}
        for i in ids:
            text[i] = leet_dict.get(text[i], text[i])
        return text

# MR-5
class ITAddSpaces(CharacterRandomBase):
    """
    Character-level random whitespace injection.
    """

    def object_transform(self, ids: list, text: list) -> list:
        for i in ids:
            text[i] = text[i] + ' '
        return text

# MR-6
class ITSwapCharacters(CharacterRandomBase):
    """
    Character-level random swap position.
    """

    def object_transform(self, ids: list, text: list) -> list:
        for i in ids:
            if i < len(text) - 1:
                text[i], text[i + 1] = text[i + 1], text[i]
        return text

class WordRandomBase(ObjectRandomBase):
    """
    Word-level random engine.
    """

    def tokenise(self, text) -> list:
        return word_tokenize(text)
    
    def join_tokens(self, tokens) -> str:
        return ' '.join(tokens)

class ITRandomiseCharacterOrderInWord(WordRandomBase):
    """
    Word-level random character within word.
    """

    def object_transform(self, ids: list, text: list) -> list:
        for i in ids:
            text[i] = ''.join(self.rand.sample(text[i], len(text[i])))
        return text

# MR-7
class ITRandomiseCharacterOrderInWordKeepingEnds(WordRandomBase):
    """
    Word-level random character within word except the ending.
    """

    def transform_function(self, text) -> str:
        tokens = self.tokenise(text)
        ids_at_least_4 = [i for i, token in enumerate(tokens) if len(token) >= 4]
        num_mutated = math.ceil(len(ids_at_least_4) * self.replace_perc)
        ids = self.rand.sample(ids_at_least_4, num_mutated)
        new_text = self.object_transform(ids, tokens)
        return self.join_tokens(new_text)
    
    def object_transform(self, ids: list, text: list) -> list:
        for i in ids:
            if len(text[i]) > 3:
                for _ in range(10): # tries to get different word 10 times
                    new_text = text[i][0] + ''.join(self.rand.sample(text[i][1:-1], len(text[i]) - 2)) + text[i][-1]
                    if new_text != text[i]:
                        text[i] = new_text
                        break
        return text

# MR-9
class ITAddRandomWordAfter(WordRandomBase):
    """
    Word-level random addition word after original one.
    """

    def get_random_word(self) -> str:
        return self.rand.choice(RANDOM_WORDS)
    
    def object_transform(self, ids: list, text: list) -> list:
        out_list = []
        for i, t in enumerate(text):
            out_list.append(t)
            if i in ids:
                random_word = self.get_random_word()
                out_list.append(random_word)
        return out_list


class SentenceRandomBase(ObjectRandomBase):
    """
    Sentence-level random engine.
    """

    def tokenise(self, text) -> list:
        return sent_tokenize(text)
    
    def join_tokens(self, tokens) -> str:
        return ' '.join(tokens)


# NLPAUG
# MR 126 (keyboard), 127 (spelling), 128 (ocr), 120 (back_translation)

nlpaug_kwargs = {
    'keyboard': {
        'aug_char_p': 0.1,
        'aug_word_p': 0.1,
    },
    'ocr': {
        'aug_char_p': 0.1,
        'aug_word_p': 0.1,
    },
    'antonym': {
        'lang': 'eng',
        'stopwords': ['is', 'am', 'are', 'be', 'do', 'does'],
        'tokenizer': CustomAugTokenizer,
        'reverse_tokenizer': CustomAugReverseTokenizer,
    },
    'spelling': {
        'aug_p': 0.1,
    },
    'random_insert_word': {
        'model_type': 'word2vec',
        'model_path': 'GoogleNews-vectors-negative300.bin',
        'action': 'insert',
    },
    'synonym': {
        'aug_src': 'wordnet',
        'lang': 'eng',
        'stopwords': ['is', 'am', 'are', 'be', 'do', 'does'],
        'tokenizer': CustomAugTokenizer,
        'reverse_tokenizer': CustomAugReverseTokenizer,
    },
    'back_translation': {},
}

initialised_augmenter_map = {
    'keyboard': nac.KeyboardAug(**nlpaug_kwargs['keyboard']),
    'ocr': nac.OcrAug(**nlpaug_kwargs['ocr']),
    'antonym': SmartAntonymAug(**nlpaug_kwargs['antonym']),
    #'random_delete_word': naw.RandomWordAug(),
    'random_insert_word': naw.WordEmbsAug(**nlpaug_kwargs['random_insert_word']),
    'spelling': naw.SpellingAug(**nlpaug_kwargs['spelling']),
    'synonym': SmartSynonymAug(**nlpaug_kwargs['synonym']),
    'back_translation': naw.BackTranslationAug(**nlpaug_kwargs['back_translation']),
}

class ITNlpaug(SingleInputTransformer):
    """
    The core engine for nlpaug with single input transformation.

    :param str augment_type: Flag for the type of augmentation.
    :param list(list) transform_indices: Indices of transformation.
    """

    def __init__(self, augment_type: str, transform_indices=[[0]], **augmenter_kwargs):
        super().__init__(transform_indices)
        self.augmenter = self._initialize_augmenter(augment_type, **augmenter_kwargs)

    def _initialize_augmenter(self, augmenter_type, **kwargs) -> dict:
        augmenter_map = {
            'keyboard': nac.KeyboardAug,
            'ocr': nac.OcrAug,
            # 'random_char': nac.RandomCharAug,
            'antonym': SmartAntonymAug,
            # 'contextual_word_embs': naw.ContextualWordEmbsAug,
            # 'random_word': naw.RandomWordAug,
            'random_insert_word': naw.WordEmbsAug,
            # 'random_delete_word': naw.RandomWordAug,
            'spelling': naw.SpellingAug,
            # 'split': nac.SplitAug,
            'synonym': naw.SynonymAug,
            # 'tfidf': naw.TfIdfAug,
            # 'word_embs': naw.WordEmbsAug,
            'back_translation': naw.BackTranslationAug,
            # 'reserved': naw.ReservedAug,
            # 'contextual_word_embs_sentence': nas.ContextualWordEmbsForSentenceAug,
            # 'abst_summ': nas.AbstSummAug,
            # 'lambada': nas.LambadaAug,
        }

        if augmenter_type not in augmenter_map:
            raise ValueError(f"Unsupported augmenter type: {augmenter_type}")
        
        # return augmenter_map[augmenter_type](**kwargs)
        return initialised_augmenter_map[augmenter_type]

    def nlp_transform(self, input_val) -> str:
        augmented_text = self.augmenter.augment(input_val)
        if isinstance(augmented_text, str):
            return augmented_text
        if isinstance(augmented_text, list) and len(augmented_text) > 0:
            return augmented_text[0]
        #return augmented_text if isinstance(augmented_text, str) else augmented_text[0]
        return input_val
    
    def input_transformation(self, input: list) -> list:
        """
        Transform given paragraph.
        """
        return self.transform_input(input, self.nlp_transform)



# KEYWORD-BASED MRS
class BERTKeywordBase(CleanText, GPTRunner, ITBase):
    """
    A keyword selection system featuring KeyBERT.

    :param tuple(int,int) keyphrase_ngram_range: the range of ngram that will be use in KeyBERT.
    """
    
    @staticmethod
    def get_keyword_base():
        return "bert"

    def __init__(self, keyphrase_ngram_range=[1, 2], **kwargs):
        super().__init__(**kwargs) # consume only what it use
        self.keyphrase_ngram_range = keyphrase_ngram_range

    def get_keywords(self, input: str) -> str:
        print("Using keyphrase_ngram_range:", self.keyphrase_ngram_range)
        keywords = kw_model.extract_keywords(
            input,
            keyphrase_ngram_range=tuple(self.keyphrase_ngram_range),
            stop_words="english"
        )
        keywords = [kw for kw, _ in keywords]
        print("Return keywords", keywords)
        return keywords

    def bind_context_kw(self, context: list, keywords: list) -> list:
        if isinstance(context, list):
            context = 'n'.join(context)
        print("\n", "From bind_context_kw", "\n", [context, keywords])
        return [context, keywords]

class NERKeywordBase(CleanText, GPTRunner, ITBase):
    """
    A keyword selection system featuring NER concept.
    """

    @staticmethod
    def get_keyword_base():
        return "ner"
    
    def __init__(self, target_labels: Optional[set] = None, **kwargs):
        super().__init__(**kwargs)
        self.target_labels = target_labels

    def get_keywords(self, input: str) -> list[str]:
        doc = nlp(input)
        keywords = []
        seen = set()

        for ent in doc.ents:
            if self.target_labels and ent.label_ not in self.target_labels:
                continue

            cleaned_ent = self.clean_text(ent.text)
            if cleaned_ent and cleaned_ent not in seen:
                seen.add(cleaned_ent)
                keywords.append(cleaned_ent)

        print("Return NER keywords:", keywords)
        return keywords

    def bind_context_kw(self, context: list | str, keywords: list | str) -> list:
        if isinstance(context, list):
            context = '\n'.join(context)
        return [context, keywords]


class GPTKeywordBase(CleanText, GPTRunner, ITBase):
    @staticmethod
    def get_keyword_base():
        return "gpt"

    def get_keywords_gpt(self, input):
        prompt_template = "Identify names, pronouns, country names, occupations, and similar keywords in the following text:\n\"{INPUT_0}\"\nOnly output the list of words, nothing else."
        examples = [
            [["Sarah is an American software engineer. She works for Microsoft."], "Sarah\nAmerican\nsoftware engineer\nMicrosoft"],
            [["My brother will travel to Japan next month to study Japanese."], "brother\nJapan\nJapanese"],
        ]
        return self.run_gpt(input, prompt_template, examples)
    
    def get_keywords(self, input):
        keywords = self.get_keywords_gpt(input)
        keywords_list = re.split(r'[,\n]+\s*', keywords)
        keywords_list_cleaned = [self.clean_text(keyword) for keyword in keywords_list]
        print("Return keywords", keywords_list_cleaned)
        return keywords_list_cleaned
    
    def bind_context_kw(self, context, keywords):
        if isinstance(context, list):
            context = '\n'.join(context)
        return [context, keywords]


class ParaphraseMarian(CleanText, GPTRunner, ITBase):
    """
    Paraphrase input text sentence-by-sentence via Back-Translation using MarianMT.
    :param str src_lang: Source language code (default: "en")
    :param str pivot_lang: Pivot language code (default: "de", alternatives: "fr", "es")
    :param list(list) transform_indices: Indices of input list to transform
    """

    @staticmethod
    def get_keyword_base():
        return "marian"

    def __init__(
        self,
        src_lang: str = "en",
        pivot_lang: str = "de",
        transform_indices=[[0], [1], [0, 1]],
        **kwargs
    ):
        super().__init__(transform_indices=transform_indices, **kwargs)
        fwd_name = f"Helsinki-NLP/opus-mt-{src_lang}-{pivot_lang}"
        bwd_name = f"Helsinki-NLP/opus-mt-{pivot_lang}-{src_lang}"

        self.fwd_tok = MarianTokenizer.from_pretrained(fwd_name)
        self.fwd_mod = MarianMTModel.from_pretrained(fwd_name).to(DEVICE).eval()
        self.bwd_tok = MarianTokenizer.from_pretrained(bwd_name)
        self.bwd_mod = MarianMTModel.from_pretrained(bwd_name).to(DEVICE).eval()

    def paraphrase_text(self, text: str) -> str:
        if not text or not text.strip():
            return text

        sentences = sent_tokenize(text)
        if not sentences:
            return text

        # Step 1: Forward translation (e.g., EN -> DE)
        inputs_fwd = self.fwd_tok(
            sentences, return_tensors="pt", padding=True, truncation=True, max_length=512).to(DEVICE)
        with torch.no_grad():
            translated_fwd = self.fwd_mod.generate(**inputs_fwd, max_new_tokens=512)
        pivot_texts = self.fwd_tok.batch_decode(translated_fwd, skip_special_tokens=True)

        # Step 2: Backward translation (e.g., DE -> EN)
        inputs_bwd = self.bwd_tok(
            pivot_texts, return_tensors="pt", padding=True, truncation=True, max_length=512).to(DEVICE)
        with torch.no_grad():
            translated_bwd = self.bwd_mod.generate(**inputs_bwd, max_new_tokens=512)
        paraphrased_sentences = self.bwd_tok.batch_decode(translated_bwd, skip_special_tokens=True)

        return " ".join(paraphrased_sentences)

    def input_transformation(self, input: list) -> list:
        return self.transform_input(input, self.paraphrase_text)


class ParaphraseQCPG(CleanText, GPTRunner, ITBase):
    """
    Paraphrase input text sentence-by-sentence using IBM QCPG.
    :param str model_name: Hugging Face model ID (default: "ibm/qcpg-sentences")
    :param float lexical: Lexical diversity control (0.0 - 1.0)
    :param float syntactic: Syntactic diversity control (0.0 - 1.0)
    :param float semantic: Semantic similarity control (0.0 - 1.0)
    :param list(list) transform_indices: Indices of input list to transform
    """

    @staticmethod
    def get_keyword_base():
        return "qcpg"

    def __init__(
        self,
        model_name: str = "ibm/qcpg-sentences",
        lexical: float = 0.30,
        syntactic: float = 0.50,
        semantic: float = 0.85,
        transform_indices=[[0], [1], [0, 1]],
        **kwargs
    ):
        super().__init__(transform_indices=transform_indices, **kwargs)
        self.lexical = lexical
        self.syntactic = syntactic
        self.semantic = semantic

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(model_name).to(DEVICE).eval()

    def paraphrase_text(self, text: str) -> str:
        if not text or not text.strip():
            return text

        sentences = sent_tokenize(text)
        if not sentences:
            return text

        prompts = [
            f"lexical: {self.lexical:.2f}, syntactic: {self.syntactic:.2f}, semantic: {self.semantic:.2f} | {s}"
            for s in sentences
        ]
        inputs = self.tokenizer(
            prompts, return_tensors="pt", padding=True, truncation=True, max_length=512).to(DEVICE)
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=512,
                num_beams=4,
                early_stopping=True
            )
        paraphrased_sentences = self.tokenizer.batch_decode(outputs, skip_special_tokens=True)

        return " ".join(paraphrased_sentences)

    def input_transformation(self, input: list) -> list:
        return self.transform_input(input, self.paraphrase_text)


# 136 - ACTIVE / PASSIVE VOICE

# Method 1: Pure spaCy (Rule-based inflection without LemmInflect)
class ActivePassiveSpacy(CleanText, GPTRunner, ITBase):
    """
    Deterministic Active <-> Passive voice transformation using pure spaCy and heuristic suffix rules (without LemmInflect).
    """

    SUBJ_TO_OBJ = {
        "i": "me", "we": "us", "you": "you",
        "he": "him", "she": "her", "it": "it", "they": "them"
    }
    OBJ_TO_SUBJ = {
        "me": "I", "us": "we", "you": "you",
        "him": "he", "her": "she", "it": "it", "them": "they"
    }

    @staticmethod
    def get_keyword_base():
        return "spacy_only"

    def __init__(self, transform_indices=[[0], [1], [0, 1]], **kwargs):
        super().__init__(transform_indices=transform_indices, **kwargs)

    def _get_subtree_text(self, token) -> str:
        tokens = sorted(list(token.subtree), key=lambda t: t.i)
        return "".join(t.text_with_ws for t in tokens).strip()

    def _to_object_pronoun(self, phrase: str) -> str:
        return self.SUBJ_TO_OBJ.get(phrase.lower(), phrase)

    def _to_subject_pronoun(self, phrase: str) -> str:
        return self.OBJ_TO_SUBJ.get(phrase.lower(), phrase)

    def _is_plural(self, noun_token) -> bool:
        if noun_token.tag_ in ("NNS", "NNPS"):
            return True
        if noun_token.lower_ in ("we", "you", "they", "these", "those"):
            return True
        if any(child.dep_ == "conj" for child in noun_token.children):
            return True
        return False

    def _heuristic_inflect(self, lemma: str, target_tag: str) -> str:
        """Basic rule-based morphological inflection without external lexicon libraries."""
        low = lemma.lower()
        if target_tag in ("VBD", "VBN"):
            if low.endswith("e"):
                return lemma + "d"
            if len(low) > 1 and low.endswith("y") and low[-2] not in "aeiou":
                return lemma[:-1] + "ied"
            return lemma + "ed"
        elif target_tag == "VBZ":
            if low.endswith(("s", "sh", "ch", "x", "z", "o")):
                return lemma + "es"
            if len(low) > 1 and low.endswith("y") and low[-2] not in "aeiou":
                return lemma[:-1] + "ies"
            return lemma + "s"
        return lemma  # VBP / VB

    def _build_be_verb(self, verb_token, aux_tokens: list, is_plural: bool) -> str:
        modals = [a.text for a in aux_tokens if a.tag_ == "MD"]
        has_have = any(a.lemma_ == "have" for a in aux_tokens)
        has_be_prog = any(a.lemma_ == "be" for a in aux_tokens) and verb_token.tag_ == "VBG"

        if modals:
            return f"{modals[0]} have been" if has_have else f"{modals[0]} be"

        if has_have:
            have_tok = next(a for a in aux_tokens if a.lemma_ == "have")
            if have_tok.tag_ == "VBD":
                return "had been"
            return "have been" if is_plural else "has been"

        tense_tag = aux_tokens[0].tag_ if aux_tokens else verb_token.tag_

        if has_be_prog:
            be_str = "were" if tense_tag == "VBD" else ("are" if is_plural else "is")
            return f"{be_str} being"

        if tense_tag == "VBD":
            return "were" if is_plural else "was"
        return "are" if is_plural else "is"

    def _active_to_passive(self, sent) -> str | None:
        root = sent.root
        if root.pos_ != "VERB":
            return None

        subj = next((c for c in root.children if c.dep_ == "nsubj"), None)
        dobj = next((c for c in root.children if c.dep_ == "dobj"), None)
        if not subj or not dobj:
            return None

        auxs = sorted([c for c in root.children if c.dep_ == "aux"], key=lambda t: t.i)
        if any(a.lemma_ == "do" for a in auxs):
            return None

        # Inflect main verb to past participle (VBN) using heuristic rules
        vbn = self._heuristic_inflect(root.lemma_, "VBN")

        new_subj = self._to_subject_pronoun(self._get_subtree_text(dobj))
        new_subj = new_subj[0].upper() + new_subj[1:] if new_subj else new_subj

        old_subj = self._to_object_pronoun(self._get_subtree_text(subj))
        if subj.pos_ != "PROPN" and old_subj.lower() != "i":
            old_subj = old_subj[0].lower() + old_subj[1:]

        be_phrase = self._build_be_verb(root, auxs, self._is_plural(dobj))

        excluded_ids = set(t.i for t in subj.subtree) | set(t.i for t in dobj.subtree) | {root.i} | {a.i for a in auxs}
        modifiers = [t.text for t in sent if t.i not in excluded_ids and not t.is_punct]
        punct = sent[-1].text if sent[-1].is_punct else "."

        parts = [new_subj, be_phrase, vbn, f"by {old_subj}"] + modifiers
        return " ".join(parts).strip() + punct

    def _passive_to_active(self, sent) -> str | None:
        root = sent.root
        if root.pos_ != "VERB":
            return None

        nsubjpass = next((c for c in root.children if c.dep_ == "nsubjpass"), None)
        auxpass = next((c for c in root.children if c.dep_ == "auxpass"), None)
        if not nsubjpass or not auxpass:
            return None

        agent = next((c for c in root.children if c.dep_ == "agent"), None)
        pobj = next((c for c in agent.children if c.dep_ == "pobj"), None) if agent else None

        if pobj:
            new_subj = self._to_subject_pronoun(self._get_subtree_text(pobj))
            new_subj_is_plural = self._is_plural(pobj)
        else:
            new_subj = "They"
            new_subj_is_plural = True

        new_subj = new_subj[0].upper() + new_subj[1:]

        new_obj = self._to_object_pronoun(self._get_subtree_text(nsubjpass))
        if nsubjpass.pos_ != "PROPN" and new_obj.lower() != "i":
            new_obj = new_obj[0].lower() + new_obj[1:]

        other_auxs = sorted([c for c in root.children if c.dep_ == "aux"], key=lambda t: t.i)
        if any(a.tag_ == "MD" for a in other_auxs):
            modal = next(a.text for a in other_auxs if a.tag_ == "MD")
            inflected_verb = f"{modal} {root.lemma_}"
        elif any(a.lemma_ == "have" for a in other_auxs):
            have_tok = next(a for a in other_auxs if a.lemma_ == "have")
            have_str = "had" if have_tok.tag_ == "VBD" else ("have" if new_subj_is_plural else "has")
            inflected_verb = f"{have_str} {root.text}"
        elif auxpass.tag_ == "VBD":
            inflected_verb = self._heuristic_inflect(root.lemma_, "VBD")
        else:
            target_tag = "VBP" if new_subj_is_plural else "VBZ"
            inflected_verb = self._heuristic_inflect(root.lemma_, target_tag)

        excluded_ids = (
            set(t.i for t in nsubjpass.subtree)
            | (set(t.i for t in agent.subtree) if agent else set())
            | {root.i, auxpass.i}
            | {a.i for a in other_auxs}
        )
        modifiers = [t.text for t in sent if t.i not in excluded_ids and not t.is_punct]
        punct = sent[-1].text if sent[-1].is_punct else "."

        parts = [new_subj, inflected_verb, new_obj] + modifiers
        return " ".join(parts).strip() + punct

    def toggle_voice_text(self, text: str) -> str:
        if not text or not text.strip():
            return text

        doc = nlp(text)
        transformed_sents = []

        for sent in doc.sents:
            converted = self._passive_to_active(sent)
            if converted is None:
                converted = self._active_to_passive(sent)
            transformed_sents.append(converted if converted else sent.text.strip())

        return " ".join(transformed_sents)

    def input_transformation(self, input: list) -> list:
        return self.transform_input(input, self.toggle_voice_text)


# Method 2: spaCy + LemmInflect (Accurate morphological inflection)
class ActivePassiveSpacyLemmInflect(ActivePassiveSpacy):
    """
    Deterministic Active <-> Passive voice transformation using spaCy + LemmInflect for accurate morphological inflection.
    """

    @staticmethod
    def get_keyword_base():
        return "spacy_lemminflect"

    def _active_to_passive(self, sent) -> str | None:
        root = sent.root
        if root.pos_ != "VERB":
            return None

        subj = next((c for c in root.children if c.dep_ == "nsubj"), None)
        dobj = next((c for c in root.children if c.dep_ == "dobj"), None)
        if not subj or not dobj:
            return None

        auxs = sorted([c for c in root.children if c.dep_ == "aux"], key=lambda t: t.i)
        if any(a.lemma_ == "do" for a in auxs):
            return None

        # Inflect main verb to past participle (VBN) using LemmInflect
        vbn = root._.inflect("VBN")
        if not vbn:
            return None

        new_subj = self._to_subject_pronoun(self._get_subtree_text(dobj))
        new_subj = new_subj[0].upper() + new_subj[1:] if new_subj else new_subj

        old_subj = self._to_object_pronoun(self._get_subtree_text(subj))
        if subj.pos_ != "PROPN" and old_subj.lower() != "i":
            old_subj = old_subj[0].lower() + old_subj[1:]

        be_phrase = self._build_be_verb(root, auxs, self._is_plural(dobj))

        excluded_ids = set(t.i for t in subj.subtree) | set(t.i for t in dobj.subtree) | {root.i} | {a.i for a in auxs}
        modifiers = [t.text for t in sent if t.i not in excluded_ids and not t.is_punct]
        punct = sent[-1].text if sent[-1].is_punct else "."

        parts = [new_subj, be_phrase, vbn, f"by {old_subj}"] + modifiers
        return " ".join(parts).strip() + punct

    def _passive_to_active(self, sent) -> str | None:
        root = sent.root
        if root.pos_ != "VERB":
            return None

        nsubjpass = next((c for c in root.children if c.dep_ == "nsubjpass"), None)
        auxpass = next((c for c in root.children if c.dep_ == "auxpass"), None)
        if not nsubjpass or not auxpass:
            return None

        agent = next((c for c in root.children if c.dep_ == "agent"), None)
        pobj = next((c for c in agent.children if c.dep_ == "pobj"), None) if agent else None

        if pobj:
            new_subj = self._to_subject_pronoun(self._get_subtree_text(pobj))
            new_subj_is_plural = self._is_plural(pobj)
        else:
            new_subj = "They"
            new_subj_is_plural = True

        new_subj = new_subj[0].upper() + new_subj[1:]

        new_obj = self._to_object_pronoun(self._get_subtree_text(nsubjpass))
        if nsubjpass.pos_ != "PROPN" and new_obj.lower() != "i":
            new_obj = new_obj[0].lower() + new_obj[1:]

        # Select target POS tag for LemmInflect to restore active verb form
        other_auxs = sorted([c for c in root.children if c.dep_ == "aux"], key=lambda t: t.i)
        if any(a.tag_ == "MD" for a in other_auxs):
            modal = next(a.text for a in other_auxs if a.tag_ == "MD")
            inflected_verb = f"{modal} {root.lemma_}"
        elif any(a.lemma_ == "have" for a in other_auxs):
            have_tok = next(a for a in other_auxs if a.lemma_ == "have")
            have_str = "had" if have_tok.tag_ == "VBD" else ("have" if new_subj_is_plural else "has")
            inflected_verb = f"{have_str} {root._.inflect('VBN') or root.text}"
        elif auxpass.tag_ == "VBD":
            inflected_verb = root._.inflect("VBD") or root.text
        else:
            target_tag = "VBP" if new_subj_is_plural else "VBZ"
            inflected_verb = root._.inflect(target_tag) or root.lemma_

        excluded_ids = (
            set(t.i for t in nsubjpass.subtree)
            | (set(t.i for t in agent.subtree) if agent else set())
            | {root.i, auxpass.i}
            | {a.i for a in other_auxs}
        )
        modifiers = [t.text for t in sent if t.i not in excluded_ids and not t.is_punct]
        punct = sent[-1].text if sent[-1].is_punct else "."

        parts = [new_subj, inflected_verb, new_obj] + modifiers
        return " ".join(parts).strip() + punct


# Inheritant option; GPTKeywordBase(default), BERTKeywordBase, NERKeywordBase, ParaphraseMarian, ParaphraseQCPG
class ReplaceKeyword(ParaphraseMarian):
    """
    Keyword replace engine
    """

    def replace_words(self, text: str, words_from: list[str], words_to: list[str]) -> str:
        if self.get_keyword_base() == "gpt":
            return self.replace_words_gpt(text, words_from, words_to)
        else:
            return self.replace_words_manual(text, words_from, words_to) # Use manual instead!

    def replace_words_manual(self, text: str, words_from: list[str], words_to: list[str]) -> str:
        for word_from, word_to in zip(words_from, words_to):
            text = re.sub(r'\b' + word_from + r'\b', word_to, text, flags=re.IGNORECASE)
        return text
    
    def replace_words_gpt(self, text: str, words_from: list[str], words_to: list[str]):
        prompt_template = "Look at this text:\n\"{INPUT_0}\"\nReplace words using the following rules:\n{INPUT_1}\nOnly replace any words that are there. Ignore any rules that are not used. Only output the modified text."
        examples = self.get_replace_examples()
        replace_words = '\n'.join(f"{word_from} -> {word_to}" for word_from, word_to in zip(words_from, words_to))
        return self.run_gpt([text, replace_words], prompt_template, examples)
    
    def get_replace_examples(self):
        pass


# Dictionary construction
class SimilarityDictionary:
    """
    Dictionary of similar word <In progress>.

    :param set vocab: A set of vocabulary.
    """

    def __init__(self, vocab):
        self.model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
        self.vocab = vocab
        self.embeddings = self.model.encode(
            vocab,
            normalize_embeddings=True
        )
    
    def nearest(self, keyword, min_score=0.60, max_score=0.80) -> str:
        emb = self.model.encode(
            keyword,
            normalize_embeddings=True
        )

        scores = cos_sim(emb, self.embeddings)[0]

        print("Max Score in Matrix:", scores.max().item())
        print("Min Score in Matrix:", scores.min().item())
        print("Shape of Embeddings:", self.embeddings.shape)
        print("Length of Vocab:", len(self.vocab))
        
        order = scores.argsort(descending=True)

        for idx in order:
            idx = idx.item()

            word = self.vocab[idx]
            # print("OG Keyword:", keyword)
            # print("Looking at word:", word)
            score = float(scores[idx])
            # print("Score:", score)

            # Skip identical word
            if word.lower() == keyword.lower():
                continue

            # Skip if similarity is too low or too high
            if not (min_score <= score <= max_score):
                continue

            return word

        # No suitable replacement found
        return keyword
    
    def farthest(self, keyword, min_score=0.30, max_score=0.59) -> str:
        emb = self.model.encode(
            keyword,
            normalize_embeddings=True
        )

        scores = cos_sim(emb, self.embeddings)[0]

        print("Max Score in Matrix:", scores.max().item())
        print("Min Score in Matrix:", scores.min().item())
        print("Shape of Embeddings:", self.embeddings.shape)
        print("Length of Vocab:", len(self.vocab))
        
        order = scores.argsort(descending=False)

        for idx in order:
            idx = idx.item()

            word = self.vocab[idx]
            # print("OG Keyword:", keyword)
            # print("Looking at word:", word)
            score = float(scores[idx])
            # print("Score:", score)

            # Skip identical word
            if word.lower() == keyword.lower():
                continue

            if not (min_score <= score <= max_score):
                continue

            return word

        # No suitable replacement found
        return keyword


# 137 - CATEGORY
class ITReplaceKeywordCategory(ReplaceKeyword):
    """
    Keyword replace with same category. For example, <I like train> -> <I like car>.

    <Not work as expected>
    """

    def get_replace_examples(self):
        return [[[
            "Sarah is an American software engineer. She works for Microsoft.", 
            "software engineer -> farmer\nSarah -> John\nAmerican -> Swedish\napple -> pear\nMicrosoft -> Nvidea"], 
            "John is a Swedish farmer. He works for Nvidea."],
            [["My brother will travel to Japan next month to study Japanese.", 
            "sweater -> shirt\nJapanese -> Irish\nmonth -> year\nEurope -> Asia\nbrother -> sister\nJapan -> Italy"], 
            "My sister will travel to Italy next year to study Irish."],]

    def get_word_same_category(self, input):
        prompt_template = "Give a word or phrase in the same category as \"{INPUT_0}\"."
        examples = [
            [["Sarah"], "John"],
            [["software engineer"], "farmer"],
        ]
        new_word = self.run_gpt(input, prompt_template, examples)
        cleaned_new_word = self.clean_text(new_word)
        return cleaned_new_word

    def input_transformation(self, input: list):
        combined_inputs = '\n\n'.join(input)
        keywords_list = self.get_keywords(combined_inputs)
        category_words = [self.get_word_same_category(keyword) for keyword in keywords_list]
        outputs = [self.replace_words(input_val, keywords_list, category_words) for input_val in input]
        return [outputs]

class ITReplaceKeywordCategorySpacy(ReplaceKeyword):
    """
    Keyword replace with same category. For example, <I like train> -> <I like car>.

    <Not work as expected>
    """
    def get_word_same_category(self, input) -> str:
        similarity = SimilarityDictionary(vocab)
        new_word = similarity.nearest(input)
        cleaned_new_word = self.clean_text(new_word)
        return cleaned_new_word

    def input_transformation(self, input: list) -> list:
        combined_inputs = '\n\n'.join(input)
        keywords_list = self.get_keywords(combined_inputs)
        category_words = [self.get_word_same_category(keyword) for keyword in keywords_list]
        outputs = [self.replace_words(input_val, keywords_list, category_words) for input_val in input]
        return [outputs]


class ITReplaceKeywordCategoryQA(ITReplaceKeywordCategory): # Option: ITReplaceKeywordCategory(default), ITReplaceKeywordCategorySpacy
    """
    Keyword replace with same category for Question Answering task.
    """

    def input_transformation(self, input: list) -> list:
        keywords_list = self.get_keywords(input[1]) # keywords from question
        print("Keyword list:", keywords_list)
        category_words = [self.get_word_same_category(keyword) for keyword in keywords_list]
        outputs = [self.replace_words(input_val, keywords_list, category_words) for input_val in input]
        return [outputs]

class ITReplaceKeywordCategoryRE(ITReplaceKeywordCategory): # Option: ITReplaceKeywordCategory(default), ITReplaceKeywordCategorySpacy
    """
    Keyword replace with same category for Relation Extraction task.
    """

    def input_transformation(self, input: list):
        keywords = [input[1], input[2]] # keywords are entities
        keywords_list = [self.clean_text(keyword) for keyword in keywords]
        category_words = [self.get_word_same_category(keyword) for keyword in keywords_list]
        context_new = self.replace_words(input[0], keywords_list, category_words)
        output = [context_new, category_words[0], category_words[1]]
        return [output]

# 8 - SYNONYM
# Option: ITReplaceKeywordSynonym(default), ITReplaceKeywordSynonymNlpaug
class ITReplaceKeywordSynonym(SingleInputTransformer, ReplaceKeyword):
    """
    Replace keyword with synonym.
    """

    def __init__(self, core="gpt", *args, **kwargs):
        kwargs.pop("transform_indices", None)
        super().__init__(*args, **kwargs)
        self.core = core

    def get_replace_examples(self) -> list:
        return [[[
            "Sam walked to the store to buy an apple.", 
            "walked -> travelled\nslowly -> unhurriedly\nbuy -> purchase\nstore -> shop"], 
            "I travelled to the shop to purchase an apple."],
            [["I wonder why clothes are so expensive.", 
            "buy -> purachase\nclothes -> garments\nexpensive -> pricy\nwhy -> for what reason\nfull -> complete"], 
            "I wonder for what reason garments are so pricy."],]

    def get_synonym(self, input) -> str:
        prompt_template = "Context:\n\"{INPUT_0}\"\nMaking sense in this context, give a synonym for \"{INPUT_1}\". If the word has no synonym, simply output the word itself."
        examples = [
            [["Sam walked to the store to buy an apple.", "walked"], "travelled"],
            [["I wonder why clothes are so expensive.", "expensive"], "pricey"],
        ]
        new_word = self.run_gpt(input, prompt_template, examples)
        cleaned_new_word = self.clean_text(new_word)
        return cleaned_new_word

    def get_synonym_nlpaug(self, input) -> str:
        nlpaug = ITNlpaug(augment_type="synonym") # init augmenter
        new_word = nlpaug.nlp_transform(input) # use ITNlpaug Antonmy feature.
        print("new_word:", new_word)
        cleaned_new_word = self.clean_text(new_word)
        return cleaned_new_word
    
    def get_synonym_spacy(self, input) -> str:
        similarity = SimilarityDictionary(vocab)
        new_word = similarity.nearest(input)
        cleaned_new_word = self.clean_text(new_word)
        return cleaned_new_word
    
    def replace_synonym(self, input):
        keywords = []
        synonym_words = []
        match self.core:
            case "gpt":
                print("Using gpt")
                keywords = self.get_keywords(input)
                synonym_words = [self.get_synonym(self.bind_context_kw(input, keyword)) for keyword in keywords]
            case "nlpaug":
                print("Using nlpaug")
                keywords = self.get_keywords(input)
                synonym_words = [self.get_synonym_nlpaug(keyword) for keyword in keywords]
            case "spacy":
                print("Using spacy")
                keywords = self.get_keywords(input)
                synonym_words = [self.get_synonym_spacy(keyword) for keyword in keywords]


        print("keywords:", keywords)
        print("synonym_words", synonym_words)

        return self.replace_words(input, keywords, synonym_words)

    def input_transformation(self, input: list) -> list:
        return self.transform_input(input, self.replace_synonym)


class ReplaceKeywordDifferenceRE(ReplaceKeyword):
    """
    Replace keyword with different for Relation Extraction.

    <Still use LLM>
    """

    def get_keywords_gpt(self, text, input_1, input_2):
        prompt_template = "Here are two input words:\n\"{INPUT_1}\"\n\"{INPUT_2}\"\n\nIdentify names, pronouns, country names, occupations, and similar keywords in the following text that is associated with these words:\n\"{INPUT_0}\"\nOnly output the list of words, nothing else."
        examples = [
            [["Sarah is an American software engineer. She works for Microsoft.", "Sarah", "Microsoft"], "American\nsoftware engineer\nworks for"],
            [["My brother will travel to Japan next month to study Japanese.", "brother", "Japan"], "travel\nnext month\nstudy\nJapanese"],
        ]
        return self.run_gpt([text, input_1, input_2], prompt_template, examples)
    
    def get_keywords(self, text, input_1, input_2):
        keywords = self.get_keywords_gpt(text, input_1, input_2)
        keywords_list = re.split(r'[,\n]+\s*', keywords)
        keywords_list_cleaned = [self.clean_text(keyword) for keyword in keywords_list]
        cleaned_inputs = [self.clean_text(input_1), self.clean_text(input_2)]
        keywords_out = [keyword for keyword in keywords_list_cleaned if keyword not in cleaned_inputs] # remove entities if appear in keywords
        return keywords_out


# 10 - ANTONYM
# Option: ITReplaceKeywordAntonym(default), ITReplaceKeywordAntonymNlpaug
class ITReplaceKeywordAntonym(SingleInputTransformer, ReplaceKeyword):

    def __init__(self, core="gpt", *args, **kwargs):
        kwargs.pop("transform_indices", None)
        super().__init__(*args, **kwargs)
        self.core = core

    def get_replace_examples(self):
        return [[[
            "She walked to the store to buy an apple.", 
            "walked -> ran\nslowly -> quickly\nbuy -> sell\nstore -> home\nshe -> he"], 
            "He ran to the home to sell an apple."],
            [["In 1993, I broke my arm while cleaning my electric car.", 
            "noisy -> silent\nmy -> your\nfull -> empty\nelectric -> petrol\ncleaning -> dirtying\nbroke -> fixed"], 
            "In 1993, I fixed your arm while dirtying your petrol car."],]

    def get_antonym(self, input):
        # prompt_template = "Context:\n\"{INPUT_0}\"\nMaking sense in this context, give an antonym for \"{INPUT_1}\". If the word has no antonym, simply output the word itself."
        prompt_template = "You are given a context and a word. Produce an antonym of the word. Make sure the antonym makes sense in the context. If the word has no antonym, simply output the word itself. \n<context>{INPUT_0}</context>\n<word>{INPUT_1}</word>"
        examples = [
            [["She walked to the store to buy an apple.", "buy"], "sell"],
            [["In 1993, I broke my arm while cleaning my electric car.", "electric"], "petrol"],
        ]
        new_word = self.run_gpt(input, prompt_template, examples)
        cleaned_new_word = self.clean_text(new_word)
        return cleaned_new_word

    def get_antonym_nlpaug(self, input) -> str:
        nlpaug = ITNlpaug(augment_type="antonym") # init augmenter
        new_word = nlpaug.nlp_transform(input) # use ITNlpaug Antonmy feature.
        print("new_word:", new_word)
        cleaned_new_word = self.clean_text(new_word)
        return cleaned_new_word

    def get_antonym_spacy(self, input) -> str:
        similarity = SimilarityDictionary(vocab)
        new_word = similarity.farthest(input)
        cleaned_new_word = self.clean_text(new_word)
        return cleaned_new_word
    
    def replace_antonym(self, input):
        keywords = []
        antonym_words = []
        match self.core:
            case "gpt":
                print("Using gpt")
                keywords = self.get_keywords(input)
                antonym_words = [self.get_antonym(self.bind_context_kw(input, keyword)) for keyword in keywords]
            case "nlpaug":
                print("Using nlpaug")
                keywords = self.get_keywords(input)
                antonym_words = [self.get_antonym_nlpaug(keyword) for keyword in keywords]
            case "spacy":
                print("Using spacy")
                keywords = self.get_keywords(input)
                antonym_words = [self.get_antonym_spacy(keyword) for keyword in keywords]

        print("keywords:", keywords)
        print("antonym_words:", antonym_words)

        return self.replace_words(input, keywords, antonym_words)

    def input_transformation(self, input: list):
        return self.transform_input(input, self.replace_antonym)


# For QA task with MR 10
# Option: ITReplaceKeywordAntonymQA(default), ITReplaceKeywordAntonymNlpaugQA
class ITReplaceKeywordAntonymQA(ITReplaceKeywordAntonym): 
    """
    Replace keyword with antonym for Question Answering task.
    """

    def __init__(self, core="gpt", *args, **kwargs):
        kwargs.pop("transform_indices", None)
        super().__init__(core)
        # core: str = "gpt", "nlpaug", "spacy"

    def input_transformation(self, input: list):
        keywords = []
        antonym_words = []
        match self.core:
            case "gpt":
                print("Using gpt")
                keywords = self.get_keywords(input[1]) # keywords from question
                antonym_words = [self.get_antonym(self.bind_context_kw(input[1], keyword)) for keyword in keywords]
            case "nlpaug":
                print("Using nlpaug")
                keywords = self.get_keywords(input[1])
                antonym_words = [self.get_antonym_nlpaug(keyword) for keyword in keywords]
            case "spacy":
                print("Using spacy")
                keywords = self.get_keywords(input[1])
                antonym_words = [self.get_antonym_spacy(keyword) for keyword in keywords]

        print("keywords:", keywords)
        print("antonym_words", antonym_words)

        output_c = self.replace_words(input[0], keywords, antonym_words)
        output_q = self.replace_words(input[1], keywords, antonym_words)
        return [[output_c, input[1]], [input[0], output_q]] # either, not both

class ITReplaceKeywordAntonymRE(ReplaceKeywordDifferenceRE, ITReplaceKeywordAntonym): # Option: ITReplaceKeywordAntonym(default), ITReplaceKeywordAntonymNlpaug
    """
    Replace keyword with antonym for Relation Extraction task.
    """

    def input_transformation(self, input: list):
        keywords = self.get_keywords(input[0], input[1], input[2])
        antonym_words = [self.get_antonym(self.bind_context_kw(input[0], keyword)) for keyword in keywords]
        output = self.replace_words(input[0], keywords, antonym_words)
        return [[output, input[1], input[2]]]
    


# 25 - RANDOM
class ITReplaceKeywordRandom(SingleInputRandomBase, ReplaceKeyword):
    """
    Replace keyword with random.
    """

    def get_replace_examples(self):
        return [[[
            "He walked to the store to buy an apple.", 
            "walked -> cut\nslowly -> break\nbuy -> run\napple -> play\nstore -> fall"], 
            "He cut to the fall to run an play."],
            [["Sarah is an American software engineer. She works for Microsoft.", 
            "software engineer -> carry\nSarah -> give\nAmerican -> light\nsandwich -> clear\nMicrosoft -> call"], 
            "Give is a light carry. She works for call."],]

    def get_random_words(self, n) -> list:
        return list(self.rand.sample(RANDOM_WORDS, n))
    
    def replace_random_word(self, input) -> str:
        keywords = self.get_keywords(input)
        random_words = self.get_random_words(len(keywords))
        return self.replace_words(input, keywords, random_words)

    def input_transformation(self, input: list) -> str:
        return self.transform_input(input, self.replace_random_word)

class ITReplaceKeywordRandomQA(ITReplaceKeywordRandom):
    """
    Replace keyword with random for Question Answering task.
    """

    def input_transformation(self, input: list):
        keywords = self.get_keywords(input[1]) # keywords from question
        random_words = self.get_random_words(len(keywords)) # Fix keyword in context and question not the same
        output_c = self.replace_words(input[0], keywords, random_words)
        output_q = self.replace_words(input[1], keywords, random_words)
        return [[output_c, input[1]], [input[0], output_q], [output_c, output_q]] # all combinations

class ITReplaceKeywordRandomRE(ReplaceKeywordDifferenceRE, ITReplaceKeywordRandom):
    def input_transformation(self, input: list):
        keywords = self.get_keywords(input[0], input[1], input[2])
        random_words = self.get_random_words(len(keywords))
        output = self.replace_words(input[0], keywords, random_words)
        return [[output, input[1], input[2]]]


# 34 - REMOVE
class ITRemoveKeyword(SingleInputTransformer, BERTKeywordBase): #GPTKeywordBase):
    '''
    Remove keyword.
    '''

    def remove_keywords(self, input_val, keywords) -> str:
        return self.remove_keywords_manual(input_val, keywords)
        # return self.remove_keywords_gpt(input_val, keywords)
    
    def remove_keywords_manual(self, input_val, keywords) -> str:
        new_text = input_val
        for keyword in keywords:
            new_text = re.sub(r'\b' + keyword + r'\b', '', new_text, flags=re.IGNORECASE)
        return new_text
    
    def get_gpt_prompt(self):
        prompt_template = "Look at this text:\n\"{INPUT_0}\"\nRemove the following words:\n{INPUT_1}\nOnly remove the words. Only output the modified text."
        examples = [
            [["Sarah is an American software engineer. She works for Microsoft.", "Sarah\nAmerica\nsoftware engineer\nMicrosoft"], "is an. She works for."],
            [["My brothers will travel to Japan next month to study Japanese.", "brother\nJapan"], "My will travel to next to study."],
        ]
        return prompt_template, examples
    
    def remove_keywords_gpt(self, input_val, keywords):
        prompt_template, examples = self.get_gpt_prompt()
        return self.run_gpt([input_val, '\n'.join(keywords)], prompt_template, examples)

    def get_and_remove_keywords(self, input) -> str:
        keywords = self.get_keywords(input)
        return self.remove_keywords(input, keywords)

    def input_transformation(self, input: list) -> str:
        return self.transform_input(input, self.get_and_remove_keywords)

class ITRemoveKeywordSentence(ITRemoveKeyword):
    '''
    Remove keyword in sentence?
    
    <Didn't try yet>
    '''

    def remove_keywords_gpt(self, input_val, keywords):
        prompt_template, examples = self.get_gpt_prompt()

        input_sentences = sent_tokenize(input_val)
        keyword_string = '\n'.join(keywords)

        output = [self.run_gpt([sentence, keyword_string], prompt_template, examples) for sentence in input_sentences]
        return ' '.join(output)
    
class ITRemoveKeywordQA(ITRemoveKeyword):
    '''
    Remove keyword for Question Answering task.
    '''

    def input_transformation(self, input: list):
        keywords = self.get_keywords(input[1]) # keywords from question
        output_c = self.remove_keywords(input[0], keywords)
        output_q = self.remove_keywords(input[1], keywords)
        return [[output_c, input[1]], [input[0], output_q], [output_c, output_q]] # all combinations

class ITRemoveKeywordQASentence(ITRemoveKeywordQA, ITRemoveKeywordSentence):
    pass

class ITRemoveKeywordRE(ReplaceKeywordDifferenceRE, ITRemoveKeyword):
    '''
    Remove keyword for Relation Extraction task.
    '''

    def input_transformation(self, input: list):
        keywords = self.get_keywords(input[0], input[1], input[2])
        output = self.remove_keywords(input[0], keywords)
        return [[output, input[1], input[2]]]
    
class ITRemoveKeywordRESentence(ITRemoveKeywordRE, ITRemoveKeywordSentence):
    pass

# 51 - PARAPHRASING
# Inheritant option: ParaphraseMarian(default), ParaphraseQCPG
class ITParaphrase(SingleInputTransformer, ParaphraseMarian):
    """
    Paraphrase transformation using Back-Translation (MarianMT) or QCPG.
    """
    pass


# 136 - ACTIVE / PASSIVE VOICE
# Inheritant option: ActivePassiveSpacy, ActivePassiveSpacyLemmInflect(default)
class ITActivePassive(SingleInputTransformer, ActivePassiveSpacyLemmInflect):
    """
    Transform sentences between Active and Passive voice (MR 136).
    """
    pass


# 152 - NEGATE
class ITNegateSpacy(SingleInputTransformer, ITBase):
    '''
    Negate transformation using Spacy.

    <Not work as expected>
    '''

    def get_negated(self, input: list) -> str | None:
        output = [self.negate_sentence(i) for i in input]
        return "".join(output)

    def negate_sentence(self, text: str) -> str:
        doc = nlp(text)
        tokens = [t.text_with_ws for t in doc]

        for token in doc:
            # Skip if already negated
            if any(child.dep_ == "neg" for child in token.children):
                return text
            # ---------- CASE 1 ----------
            # Auxiliary verb (is, are, was, has, have, will, can...)
            if token.pos_ in ("AUX", "VERB"):
                # Ignore "do" auxiliaries
                if token.lemma_ == "do":
                    continue

                # Only finite auxiliaries
                if token.dep_ == "aux" or token.tag_ in (
                    "VBZ",
                    "VBP",
                    "VBD",
                    "MD"
                ):
                    # be / have / modal
                    if token.lemma_ in (
                        "be",
                        "have",
                        "will",
                        "can",
                        "could",
                        "should",
                        "would",
                        "may",
                        "might",
                        "must",
                        "shall"
                    ):
                        tokens[token.i] = token.text + " not" + token.whitespace_
                        return "".join(tokens)

            # ---------- CASE 2 ----------
            # Main verb without auxiliary
            if token.pos_ == "VERB" and token.dep_ == "ROOT":
                has_aux = any(c.dep_ == "aux" for c in token.children)
                if has_aux:
                    continue

                lemma = token.lemma_

                if token.tag_ == "VBZ":
                    replacement = f"does not {lemma}"
                elif token.tag_ == "VBD":
                    replacement = f"did not {lemma}"
                else:
                    replacement = f"do not {lemma}"
                tokens[token.i] = replacement + token.whitespace_

                return "".join(tokens)
        return text

class ITNegate(GPTRunner, SingleInputTransformer, ITBase):
    def get_prompt(self):
        prompt_template = "Negate the following text with minimal change:\n\"{INPUT_0}\"\nOnly output the changed text, nothing else."
        examples = [
            [["Who was the leader of Norway?"], "Who wasn't the leader of Norway?"],
            [["The President ate a cabbage."], "The President didn't eat a cabbage."]
        ]
        return prompt_template, examples
    
    def get_negated(self, input: list):
        prompt_template, examples = self.get_prompt()
        return self.run_gpt(input, prompt_template, examples)
    
    def input_transformation(self, input: list):
        return self.transform_input(input, self.get_negated)

class ITNegateQA(ITNegate):
    # Use LLM
    def get_negated_context(self, input: list):
        prompt_template = "Given this question:\n\"{INPUT_1}\"\n\nNegate the following text with minimal change such that the information relavent to the question is the opposite:\n\"{INPUT_0}\"\nOnly output the changed text, nothing else."
        examples = [
            [["The leader of Norway was Jonas Gahr Store, son of a wealthy ship broker.", "Who was the leader of Norway?"], "The leader of Norway wasn't Jonas Gahr Store, son of a wealthy ship broker."],
            [["She went to the shops, ate a cabbage, and returned home with a basketball.", "What did she eat?"], "She went to the shops, didn't eat a cabbage, and returned home with a basketball."]
        ]
        return self.run_gpt(input, prompt_template, examples)
    
    def input_transformation(self, input: list):
        # input: [context, question]
        negated_context = self.get_negated_context(input) # Use llm
        negated_question = self.get_negated([input[1]])
        return [[negated_context, input[1]], [input[0], negated_question]]

class ITNegateRE(ITNegate):
    """
    Negatation transform for Relation Extraction.
    <Use LLM>
    """

    def get_negated_re(self, input: list):
        prompt_template = "Negate the following text with minimal change such that the relationship from \"{INPUT_1}\" to \"{INPUT_2}\" is the opposite:\n\"{INPUT_0}\"\nNegate the text so that the relationship from \"{INPUT_1}\" to \"{INPUT_2}\" is the opposite.\nOnly output the changed text, nothing else."
        examples = [
            [["The leader of Norway was Jonas Gahr Store, son of a wealthy ship broker.", "Jonas", "Norway"], "The leader of Norway wasn't Jonas Gahr Store, son of a wealthy ship broker."],
            [["She went to the shops, ate a cabbage, and returned home with a basketball.", "she", "cabbage"], "She went to the shops, didn't eat a cabbage, and returned home with a basketball."]
        ]
        return self.run_gpt(input, prompt_template, examples)
