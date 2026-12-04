"""Screen descriptions and belief context against preregistered lexical rules."""

import re

from anchor import tokens

# Words shared by behavior descriptions and prompts that supply no specific subject.
GENERIC = """
actually after again already always another answer answers appear appears around asked asking
attention before become being better between both briefly candidate candidates certain
clear clearly compared complete completely conclusion considered consistent context continue
conversation could detail details directly different during either example examples exchange
explain explanation expresses facial fairly feeling first fluency focus follows general
gesture gestures gives glance going happen hesitation however including indicates instance
instead interview itself kinda language later level lightly likely listen little longer looking
meaning mentioned moment movement natural nearly neutral nearly mostly often onset opinion
other others overall particularly pauses briefly person personal perspective places point
position practical preference primary question questions quickly rather reason recall regard
remain repeat repeated response responses second sentence sequence short signal simple
slightly slower smiling sometimes speaks speech specific stable starts states steady
still structure subject support taking their there these thing things think thinking
those though through together toward transition trying under usual uses varies verbal
voice volume whether while whole without would words wording yeah really usually
myself yourself themselves someone something anything everything talking talk
because people having might being begin before toward seeming sounds spoken talks anyone everyone
although staring without forms words describes feeling positive friendly familiar usually given
thing talking really speak feeling feelings taking takes giving takes saying making making happen
than then them about among below above across along ought shall until since from under
expressed conveyed showed visibly smiled gestures small larger exact exactness
clarity fluent smoothly stressed maintaining lasting expected responding pauses paused
makes provided provide follow following followed sudden briefly noticeably
which where whenever whose front right stays responds offers keeps listening options variety
progress forward single toward throughout gaze eyeline volume base
""".split()
GENERIC = set(GENERIC)
EXAMINER = re.compile(
    r"\b(?:examiner|interviewer|proctor|invigilator|questioner|prompter|test[- ]giver|"
    r"follow[- ]up|prompt(?:ed|s|ing)?|re[- ]?ask\w*|rephras\w*|interrupt\w*|"
    r"redirect\w*|clarif\w*|turn[- ]taking|"
    r"next (?:question|topic|turn)|topic (?:change|switch)|"
    r"(?:breaks?|cuts?) in|asks? (?:for|again|the candidate)|"
    r"(?:was|is|when|if) asked)\b", re.I)
PROPER = re.compile(r"\b(?:[A-Z]{2,}|[A-Z][a-z]+(?:[-'][A-Z]?[a-z]+)?)\b")
SENTENCE_EDGE = re.compile(r"(?:^|[.!?])\s*[^\w]*$")
SUFFIX = re.compile(r"(?:'s|ies|(?<=ch)es|(?<=sh)es|(?<=[sxz])es|s)$")
SHORT_TOPIC = set("book city club exam film food game home jobs name park pets room shop town trip work".split())


def stem(word):
    if len(word) < 5 or word.endswith("ss"):
        return word
    return SUFFIX.sub(lambda match: "y" if match[0] == "ies" else "", word)


GENERIC_STEMS = {stem(word) for word in GENERIC}
PROPER_GENERIC = {"A", "An", "I", "The", "He", "She", "They", "It", "Their", "His", "Her"}


def proper_names(text, include_edges=False):
    matches = set()
    for match in PROPER.finditer(text):
        term = match[0]
        at_edge = SENTENCE_EDGE.search(text[:match.start()])
        if term not in PROPER_GENERIC and (include_edges or not at_edge or term.isupper()):
            matches.add(term.lower())
    return matches


def source_terms(turns):
    topic, proper = set(), set()
    for turn in turns:
        for text in (turn["Q"], turn["A"]):
            topic.update(stem(word) for word in tokens(text)
                         if (len(word) >= 5 and word.isalpha()) or word in SHORT_TOPIC)
            proper.update(proper_names(text))
    return topic - GENERIC_STEMS, proper - GENERIC_STEMS


def screen(text, topic_terms, source_names):
    words = set(tokens(text))
    topic_hits = {word for word in words if stem(word) in topic_terms}
    name_hits = proper_names(text) | (proper_names(text, include_edges=True) & source_names)
    # Source names also catch a copied name that the model lowercases.
    name_hits |= words & source_names
    return {kind: sorted(values) for kind, values in {
        "topic_words": topic_hits,
        "examiner_actions": {match[0].lower() for match in EXAMINER.finditer(text)},
        "proper_names": name_hits,
    }.items() if values}
