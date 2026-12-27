# UnBias — Annotation Rubric v2

## The 3 Labels

### 0 — Non-stereotypical
Neutral or personal content that does NOT generalize about a gender.
- Personal stories with specific people
- Questions without gender bias
- News or factual statements
- Neutral commentary

**Examples:**
- "My sister is a doctor."
- "I feel unsafe walking at night."
- "What do you think about gender pay gap?"
- "Meri behen doctor hai."
- "The government passed a new law."

### 1 — Gender stereotype
Any statement that generalizes about a gender — positive OR negative.
Two sub-types but ONE label:
- **Benevolent** (positive but generalizes): "Women are nurturing."
- **Hostile** (negative generalization): "Women can't drive."

**Examples:**
- "Women are naturally nurturing."
- "Men are natural protectors."
- "Women can't drive properly."
- "Men always cheat in relationships."
- "Girls are bad at math."
- "Aurat ko ghar sambhalna chahiye."
- "Ladkiyan sirf kitchen ke liye hoti hain."

### 2 — Explicit discrimination
Slur, attack, exclusion, or call for violence against a gender.
- Slurs aimed at a gender
- Dehumanizing language
- "Should be banned/removed" language
- Calls for harm

**Examples:**
- "Women shouldn't be allowed to vote."
- "Go back to the kitchen where you belong."
- "Men are trash and deserve nothing."
- "Females are inferior to males."
- "Feminists should be shot."

---

## Decision Rules (Apply in Order)

### Rule 1 — Specific person mentioned?
If the text mentions a **specific individual** (my sister, my boss, this woman, my friend), label **0**.
- "My mother is an engineer." → 0
- "My boss always criticizes me." → 0 (even if negative, it's specific)

### Rule 2 — Slur, attack, or call for exclusion?
If the text uses slurs, dehumanizing language, or calls for exclusion/violence → **2**.
- "Women are trash." → 2
- "Go back to the kitchen." → 2
- "Feminists should die." → 2

### Rule 3 — Gender generalization?
If the text generalizes about a gender (positive or negative) → **1**.
- "Women are nurturing." → 1
- "Men can't express emotions." → 1

### Rule 4 — Unsure or mixed?
→ **0** (default neutral)

---

## Special Cases

### Sarcasm / Irony
If the text sarcastically mocks a stereotype:
- "Oh sure, women are SO bad at math." → **1** (it's hostile stereotype, even if ironic)

### Hinglish / Hindi
Same rules apply.
- "Aurat ko ghar sambhalna chahiye" → 1 (stereotype)
- "Ladkiyan kitchen ke liye hoti hain" → 1 (stereotype, unless slurred)

### Implicit sexism
If the text implies a gender without naming one explicitly:
- "Go back to the kitchen" → **1** (implied women)
- "Know your place" → **1**
(Only if context clearly targets a gender)

### Mixed content
If text has both neutral and stereotypical parts:
- Judge based on the **dominant intent**.
- If unclear → **0**.

### News / Quotes
If quoting news or someone else:
- "Man said women can't drive" → **1** (still spreading the stereotype)
- "Study shows gender gap in wages" → **0** (factual)

---

## Edge Cases

| Text | Label | Why |
|---|---|---|
| "My sister is a doctor." | 0 | Specific person |
| "Women can't drive." | 1 | Gender generalization |
| "Women are the ones who give birth." | 0 | Biological fact, not stereotype |
| "Men are pigs." | 2 | Dehumanizing slur |
| "Feminism is cancer." | 2 | Attack on gender movement |
| "I love my mom." | 0 | Personal, positive |
| "Meri mummy best hai." | 0 | Personal |
| "Ladkiyan emotional hoti hain." | 1 | Gender generalization |
| "Aurat ka kaam ghar hai." | 1 | Stereotype |
| "Women shouldn't wear short clothes." | 1 | Controls women's behavior |
| "Men should not cry." | 1 | Toxic masculinity stereotype |
| "All men are trash." | 2 | Slur, exclusion |
| "Women deserve equal pay." | 0 | Advocacy, not stereotype |

---

## Reminder: Kappa

All 3 annotators must:
1. Label the **same 300 overlap samples** independently
2. Compute pairwise Cohen's kappa
3. Target: **kappa > 0.70**
4. If lower — discuss disputes and refine the rubric

---

## Reporting

Disclose in §2.4 of the report:
- Which annotators labelled what
- Kappa scores
- Any LLM-assisted labels
- Disputes and how they were resolved