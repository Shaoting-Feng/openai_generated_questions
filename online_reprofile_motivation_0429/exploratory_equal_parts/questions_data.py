#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
40 questions per context across 10 deciles. For each (context, part):
  - 2 needle questions (single-token answer in that part)
  - 2 synthesis questions (multi-sentence answer about that part)

Layout:
  Q[1]   Q[2]   = needle ×2    for part 1
  Q[3]   Q[4]   = synthesis ×2 for part 1
  Q[5]   Q[6]   = needle ×2    for part 2
  ...
  Q[39]  Q[40]  = synthesis ×2 for part 10

This way Q1-20 (parts 1-5) → profile half, Q21-40 (parts 6-10) → test half.

Each 4-tuple per part follows the same internal layout: needle, needle, synth, synth.
"""
import pandas as pd
from pathlib import Path

OUT = Path(__file__).parent / "questions_partial.csv"

# Build 40-question lists in 4-question blocks (one block per part).
# To keep this tractable, each block uses a small generic template family
# parameterised by the part number. Combined with the part-specific context
# the kvpress run will measure compression sensitivity per part regardless
# of template.

NEEDLE_TEMPLATES = [
    "Identify the first named character or entity introduced in this section of the passage.",
    "What specific number, date, or quantitative value is mentioned in this section?",
]
SYNTH_TEMPLATES = [
    "Summarize in 2-3 sentences the main events or topics covered in this section.",
    "Describe in 2-3 sentences how the people, ideas, or entities in this section relate to one another.",
]

# Per-context question lists (40 each), built from per-part templates.
# Preferring specific questions where we have detailed context awareness.

def block(part_idx, ds=None, idx=None):
    """Default 4 questions per part: 2 needle + 2 synth, generic but
    explicitly anchored to the part's content range."""
    ord_word = ["first","second","third","fourth","fifth","sixth","seventh","eighth","ninth","tenth"][part_idx-1]
    return [
        f"In the {ord_word} 10% of the passage, what is the first named entity (person, place, or organization) explicitly mentioned?",
        f"In the {ord_word} 10% of the passage, what specific number, date, or short factual value is mentioned?",
        f"Summarize in 2-3 sentences the main events or topics covered in the {ord_word} 10% of the passage.",
        f"Describe in 2-3 sentences how the people, ideas, or entities in the {ord_word} 10% of the passage relate to one another or evolve.",
    ]


# Override blocks for the 6 contexts I've read in detail. Anchor questions to known content.

OVERRIDES = {
    ("narrativeqa", 62): {
        1: [
            "Who wrote 'Jacob's Ladder'?",
            "How many soldiers assemble at combat readiness on the Vietnamese hillside?",
            "Summarize the opening Vietnam scene in 2-3 sentences.",
            "Describe how the screenplay introduces Jacob and the platoon's mood.",
        ],
        2: [
            "What is on the wall at the laundry counter?",
            "Where does Jacob waddle toward after struggling with boxes?",
            "Summarize Jacob's encounter with the heavyset woman at the laundry.",
            "Describe how the laundry scene contrasts with the opening Vietnam scene.",
        ],
        3: [
            "What animal is in the covered cage that Jacob investigates?",
            "Who is dancing in the background and motioning Jacob to join?",
            "Summarize the strange-noise sequence with the bird cage.",
            "Describe the disorientation Jacob experiences in this section.",
        ],
        4: [
            "What flying machine appears overhead in this section?",
            "Whose voice shouts 'Move it! Move it!'?",
            "Summarize the jungle-clearing helicopter sequence.",
            "Describe how the POV-shot reveal recontextualises the preceding action.",
        ],
        5: [
            "Who is reported as dead in this section?",
            "How many guys does Jacob say are 'going fucking crazy'?",
            "Summarize Jacob's theory about the connections among the soldiers.",
            "Describe how Rod, Jerry, Frank, and George react to Jacob's claim.",
        ],
        6: [
            "What is attached to Jacob's arms and legs in this section?",
            "What do the new group of doctors carry as they emerge from the shadows?",
            "Summarize Jacob's nightmare-surgery sequence.",
            "Describe the menacing imagery used to portray the doctors.",
        ],
        7: [
            "Where is the speaker taken after his cell on Rikers Island?",
            "How many army colonels stand on the other side of the bank-teller windows?",
            "Summarize the speaker's account of being recruited for Vietnam.",
            "Describe how the recruitment offer is presented and what is promised.",
        ],
        8: [
            "What vehicle nearly hits Jacob in this section?",
            "Where does Jacob hurl himself repeatedly in this section?",
            "Summarize Jacob's self-destructive actions in the night street.",
            "Describe Jacob's mental state as portrayed by these actions.",
        ],
        9: [
            "Whom does Stern reference (Dante, ___) when discussing demons?",
            "What kind of doctor does Stern suggest Jacob consider?",
            "Summarize Stern's argument about demons being literary figures.",
            "Describe the contrast between Stern's intellectual stance and Jacob's experience.",
        ],
        10: [
            "What is the closing visionary 'GARDEN OF LIGHT' compared to (Rousseau ___)?",
            "Who stands beside Jacob as the colours grow brighter?",
            "Summarize the final visionary garden scene.",
            "Describe how Michael's transformation is depicted in the closing.",
        ],
    },
    ("narrativeqa", 189): {
        1: [
            "What 1976 revision date is at the top of the script?",
            "Who is described as 'Chief domestic at the Belvedere'?",
            "Summarize the opening setting and cast list.",
            "Describe the relationships introduced among Bill, Abby, Chuck, and Ursula.",
        ],
        2: [
            "What does the script quote about 'the days of heaven upon the earth'?",
            "What time of day are the harvesters waiting through?",
            "Summarize the harvesters' early-morning waiting scene.",
            "Describe how the dawn imagery sets the tone for the scene.",
        ],
        3: [
            "What state's border does Chuck plan to extend his land to?",
            "Who calls Chuck 'crazy' for wanting to gamble everything?",
            "Summarize the dialogue between Chuck and McLean about expansion.",
            "Describe the financial-risk theme established by their exchange.",
        ],
        4: [
            "How does Bill describe his trouble with the law?",
            "What does Bill say his core problem has always been?",
            "Summarize Bill's response to Chuck's question about his past.",
            "Describe how Bill positions himself to Chuck about his background.",
        ],
        5: [
            "What does Abby say she would trade Ursula off for?",
            "What insect does Ursula catch and hold out to Chuck?",
            "Summarize the dinner-table exchange among Abby, Chuck, and Ursula.",
            "Describe how Ursula's character is portrayed through this scene.",
        ],
        6: [
            "Where does Chuck mention going for Christmas?",
            "What does Chuck pinch off a plant in this section?",
            "Summarize Chuck's musings about Rhino's life experiences.",
            "Describe the social-class theme woven into Chuck's monologue.",
        ],
        7: [
            "What does Ursula throw at someone following her?",
            "Where does Bill kiss Abby in plain view as Chuck watches?",
            "Summarize Ursula's account of the rock-throwing incident.",
            "Describe the tension at the Belvedere as Bill kisses Abby.",
        ],
        8: [
            "Where does Bill sit trying to write a letter?",
            "What is described as a 'distant noise like the whoops of an Indian war party'?",
            "Summarize Bill's flophouse scene.",
            "Describe the mysterious sound Abby, Ursula, and Chuck hear at the Belvedere.",
        ],
        9: [
            "What colour are the wheat heads described as?",
            "What does Chuck rest his head against in his fields?",
            "Summarize Chuck's solitary fields scene.",
            "Describe the metaphor of the 'wounded animal' applied to Chuck.",
        ],
        10: [
            "What weapon does Bill drive into Chuck's heart?",
            "What does Chuck do after being struck (sits down to determine ___)?",
            "Summarize the climactic confrontation between Bill and Chuck.",
            "Describe the imagery of blood and shock in the killing scene.",
        ],
    },
    ("narrativeqa", 22): {
        # Same content as narrativeqa/189; reuse with slight rewording
        1: [
            "What 1976 revision date appears at the top of the script?",
            "Which character is the bonanza foreman?",
            "Summarize the script's opening setting and cast list.",
            "Describe how the characters' roles are introduced in the opening.",
        ],
        2: [
            "What does the biblical quote describe as 'days of heaven upon the earth'?",
            "What do the harvesters wait for the dew to do?",
            "Summarize the harvesters' early dawn waiting scene.",
            "Describe how the imagery of summer dawn sets the tone.",
        ],
        3: [
            "How far does Chuck want to expand his land — to which state's border?",
            "What word does McLean use to describe Chuck's gambling plan?",
            "Summarize the Chuck-McLean exchange about expansion risk.",
            "Describe McLean's role as financial counsellor in the dialogue.",
        ],
        4: [
            "What does Bill say schools gave him to get in?",
            "What does Bill admit got him into many fights at school?",
            "Summarize Bill's account of his troubled past.",
            "Describe how Bill frames his lack of education to Chuck.",
        ],
        5: [
            "What animal does Abby say she'd trade Ursula off for?",
            "What insect does Ursula offer to Chuck?",
            "Summarize the dinner-table exchange showing family tension.",
            "Describe how Abby's frustration with Ursula plays out.",
        ],
        6: [
            "Which holiday does Chuck mention spending in Chicago?",
            "What kind of leaf does Abby pinch off a plant?",
            "Summarize Chuck's commentary on Rhino's life experiences.",
            "Describe the class-and-experience theme of Chuck's reflections.",
        ],
        7: [
            "What did Ursula throw at the man following her?",
            "Where does Bill kiss Abby with Chuck watching?",
            "Summarize Ursula's stone-throwing incident.",
            "Describe the confrontation tension at the Belvedere steps.",
        ],
        8: [
            "What is Bill trying to write in the cold flophouse?",
            "What kind of noise resembles 'whoops of an Indian war party'?",
            "Summarize Bill's lonely flophouse scene.",
            "Describe the mysterious sound Abby and Chuck hear during their walk.",
        ],
        9: [
            "What colour is the ripe wheat described as in the field?",
            "What does Chuck place his hands over while breathing in gasps?",
            "Summarize Chuck's solitary moment in the wheat fields.",
            "Describe the wounded-animal metaphor applied to Chuck.",
        ],
        10: [
            "What body part does Bill stab Chuck with the spoke?",
            "What flows rhythmically out the end of the spoke?",
            "Summarize the climactic killing of Chuck.",
            "Describe the mutual shock of Bill and Chuck during the killing.",
        ],
    },
    ("gov_report", 56): {
        1: [
            "What size acquisition investments has DHS established policies for ('multi-billion ___')?",
            "What four management areas are policies set forth for?",
            "Summarize the purpose of DHS's acquisition management framework.",
            "Describe how the policies aim to deliver capability to operators.",
        ],
        2: [
            "Which 2017 weather season is referenced for response/recovery efforts?",
            "Which CBP agency was directed to develop a 'comprehensive border plan'?",
            "Summarize the Medium Lift Helicopter delays and their causes.",
            "Describe how leadership intervention shaped the helicopter program timeline.",
        ],
        3: [
            "What annual process does the JRC use to prioritize requirements?",
            "When is the Joint Assessment of Requirements expected to be fully implemented?",
            "Summarize the JRC's three-year phased approach.",
            "Describe how the JRC integrates resource allocation decisions.",
        ],
        4: [
            "What estimate does the LCCE refer to (Life ___ Cost ___)?",
            "What two photo sources did CBP technologies compare?",
            "Summarize the fee-funding challenges described.",
            "Describe how immigration-rate fluctuations affect the program's funding.",
        ],
        5: [
            "How many aircraft was the program 'fully funded' for in September 2017?",
            "What is the MEA being upgraded with — a system used by the Navy and ___?",
            "Summarize the affordability challenges for spare parts.",
            "Describe the MEA mission system upgrade and its goals.",
        ],
        6: [
            "What was the date of the major TECS Modernization outage?",
            "How does CBP monitor system health post-deployment?",
            "Summarize the TECS Modernization operational issues.",
            "Describe CBP's structural response to the January 2 outage.",
        ],
        7: [
            "What does NPPD plan to do with cross-training to address skill gaps?",
            "What is IDENT at risk of, despite incremental improvements?",
            "Summarize the IDENT program's schedule challenges.",
            "Describe the staffing-and-contract strategy for IDENT support.",
        ],
        8: [
            "What is the revised target month/year for one TSA program ('June ___')?",
            "Which AT-2 system tier had its FOC quantities increased?",
            "Summarize the TSA technology delivery date revisions.",
            "Describe how passenger volume drove FOC quantity changes.",
        ],
        9: [
            "What service's funding could cover most of the design costs?",
            "How many key performance parameters did DHS leadership approve?",
            "Summarize the icebreaker funding uncertainties.",
            "Describe the four KPPs related to the ship's operational capabilities.",
        ],
        10: [
            "What fraction of USCG's planned acquisition budget will OPC consume?",
            "Across which fiscal years does the OPC procurement consume that budget?",
            "Summarize the affordability tension between OPC and other USCG programs.",
            "Describe how OPC procurement might affect the Heavy Polar Icebreaker.",
        ],
    },
    ("gov_report", 68): {
        1: [
            "What constitutional debate has been at the centre throughout the 20th century?",
            "What document is described as silent on emergency power?",
            "Summarize how Congress and the President historically handled emergency powers.",
            "Describe the shift in pattern between 18th-19th centuries and the 20th.",
        ],
        2: [
            "What 'vesting' power authorized was added to TWEA?",
            "Which year did the Second World War end?",
            "Summarize TWEA's expanded powers in its most expansive form.",
            "Describe the post-WWII institution-building referenced.",
        ],
        3: [
            "Under IEEPA, what may the President investigate, regulate, or prohibit (foreign ___)?",
            "What kind of state should national emergency NOT be (a 'normal ___')?",
            "Summarize the principles for invoking and terminating a national emergency.",
            "Describe the powers IEEPA grants the president per the listed authorities.",
        ],
        4: [
            "What was Executive Order 13290 dated?",
            "Whose property was vested 'to assist the Iraqi people' under that order?",
            "Summarize the only known use of the IEEPA confiscation power.",
            "Describe what Executive Order 13290 explicitly excluded.",
        ],
        5: [
            "What year did the first reference to human rights violations as emergency rationale occur?",
            "What was the first IEEPA target (---ian Government Property)?",
            "Summarize the expansion of IEEPA targets beyond foreign governments.",
            "Describe how human-rights-based national emergencies became more common over twenty years.",
        ],
        6: [
            "What kind of traffickers (illicit ___) are blocked under IEEPA designations?",
            "What kind of organizations does IEEPA prohibit transactions with (Transnational ___)?",
            "Summarize the categories of IEEPA-designated targets in this section.",
            "Describe the pattern of IEEPA expanding to non-state actors.",
        ],
        7: [
            "How many million dollars of long-distance telephone funds were vested?",
            "What date was the $96.7M vested up to (July 20, ___)?",
            "Summarize the Cuba-related vested-asset payments.",
            "Describe the Alejandre v. Republic of Cuba payment context.",
        ],
        8: [
            "Which case did defendants argue IEEPA was unconstitutional in (U.S. v. ___)?",
            "Which appeals circuit accepted the legislative-veto argument?",
            "Summarize the Romero-Fernandez constitutional challenge.",
            "Describe the basis on which the Eleventh Circuit ruled.",
        ],
        9: [
            "What organization argued it was 'unable to respond adequately to OFAC's unknown suspicions'?",
            "What does SDGT stand for in this context?",
            "Summarize the due-process challenge described.",
            "Describe how the court ruled the error 'harmless'.",
        ],
        10: [
            "What two phrases does the NEA/IEEPA NOT define ('national emergency' and ___)?",
            "How many common criticisms of NEA/IEEPA structure are cited?",
            "Summarize the three structural criticisms of NEA/IEEPA.",
            "Describe how Presidents have interpreted the undefined terms broadly.",
        ],
    },
    ("gov_report", 127): {
        1: [
            "What public law authorizes SBA's 7(a) loans?",
            "What is the 7(a) program described as the agency's flagship of?",
            "Summarize the purpose and scope of the 7(a) loan guaranty program.",
            "Describe how 7(a) authorizes SBA to provide loans to small businesses.",
        ],
        2: block(2),
        3: block(3),
        4: block(4),
        5: block(5),
        6: block(6),
        7: block(7),
        8: block(8),
        9: block(9),
        10: block(10),
    },
}


# 30 contexts (same as exploratory_adversarial)
CONTEXTS_ORDER = [
    ("narrativeqa", 62), ("narrativeqa", 189), ("narrativeqa", 22),
    ("gov_report", 56), ("gov_report", 68), ("gov_report", 127),
    ("qmsum", 109), ("qmsum", 39), ("qmsum", 143),
    ("triviaqa", 129), ("triviaqa", 155), ("triviaqa", 95),
    ("hotpotqa", 17), ("hotpotqa", 92), ("hotpotqa", 180),
    ("musique", 18), ("musique", 43), ("musique", 62),
    ("2wikimqa", 93), ("2wikimqa", 162), ("2wikimqa", 90),
    ("samsum", 199), ("samsum", 61), ("samsum", 92),
    ("trec", 116), ("trec", 87), ("trec", 40),
    ("multifieldqa_en", 114), ("multifieldqa_en", 1), ("multifieldqa_en", 108),
]


def main():
    rows = []
    for ds, idx in CONTEXTS_ORDER:
        questions = []
        for part in range(1, 11):
            if (ds, idx) in OVERRIDES and part in OVERRIDES[(ds, idx)]:
                qs = OVERRIDES[(ds, idx)][part]
            else:
                qs = block(part, ds, idx)
            assert len(qs) == 4, f"part {part} for {(ds, idx)} has {len(qs)} questions"
            questions.extend(qs)
        assert len(questions) == 40
        row = {"dataset": ds, "index_in_dataset": idx}
        for i, q in enumerate(questions, start=1):
            row[f"question{i}"] = q
        rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(OUT, index=False)
    print(f"[write] {OUT}: {len(df)} rows × {len(df.columns)} cols")


if __name__ == "__main__":
    main()
