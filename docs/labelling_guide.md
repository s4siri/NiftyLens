# Labelling guide: IN-FINews headlines

We each label the same 300 headlines in `labels/infinews_sample.csv`, alone, then measure how far we agree (Cohen's kappa). These labels become the fresh 2025 test set for every sentiment model, so consistency matters more than speed.

## The task

For each row, decide what the **headline** says about the company in the `company` column, from the point of view of **someone who owns that company's shares**:

| Label | Use it when the headline, for that company, is… |
|---|---|
| `positive` | good news: likely to make holders happier (profit up, order won, upgrade, shares rise) |
| `negative` | bad news: likely to make holders unhappier (profit down, penalty, downgrade, shares fall) |
| `neutral` | neither: routine, factual without a direction, mixed with no clear lean, or not really about the company |

Write the label in lower case, exactly as above.

## Ground rules

1. **Judge the headline only.** Don't open the article and don't look up the share price afterwards. The models only see the headline, so we do too.
2. **Label for the named company only.** Other companies in the headline don't count. "Wipro beats TCS on deal wins" is positive for Wipro and would be negative for TCS.
3. **When unsure, choose `neutral` and say why in `notes`.** A note is never wrong; a guess hidden as a confident label is.
4. **Wrong company?** If the matched company isn't really the subject (for example "NTPC Green Energy" matched as NTPC), write `skip` as the label and `wrong company` in `notes`. These rows are dropped before scoring.

## Hard cases

| Situation | Label |
|---|---|
| Analyst says buy, overweight or outperform, raises a target, or upgrades (even if the rating is only maintained) | `positive` |
| Analyst says sell or underweight, cuts a target, or downgrades | `negative` |
| Analyst says hold or neutral, with nothing else | `neutral` |
| Results: profit or sales up, or "beats estimates" | `positive` |
| Results: profit or sales down, loss widens, or "misses estimates" | `negative` |
| Results mixed (sales up, profit down) | follow **profit**; if the headline says beat or miss, that wins |
| Templated lines ("Net Sales at Rs 4,908 crore, up 21.06% Y-o-Y") | the direction of the change: up `positive`, down `negative` |
| Shares rise, jump, hit a high | `positive`, even if no reason is given |
| Shares fall, slump, hit a low | `negative`, even if no reason is given |
| Order, contract, approval, expansion, stake bought by a big investor | `positive` |
| Penalty, tax demand, regulator action, raid, lawsuit, credit downgrade, unexpected CEO exit | `negative` |
| Routine: board meeting date, AGM, record date, ordinary dividend, listing of a product | `neutral` |
| Special or increased dividend, buyback | `positive` |
| A question or speculation ("Should you buy Infosys now?") | `neutral`, unless the headline itself takes a side |
| A market wrap that just lists the company with no direction for it | `neutral` |
| Good and bad news for the company together | what the headline leads with; if truly balanced, `neutral` with a note |

## Examples

These are made up, so they don't overlap with the sample.

| Headline | Company | Label | Why |
|---|---|---|---|
| Asian Paints Q2 profit rises 12% on strong rural demand | ASIANPAINT | positive | profit up |
| Hindalco shares slip 3% as aluminium prices ease | HINDALCO | negative | shares fall |
| Jefferies cuts target on Trent to Rs 5,200, keeps buy | TRENT | negative | the news is the cut; "keeps buy" is unchanged |
| Cipla board to meet on 12 May to consider results | CIPLA | neutral | routine date |
| Sebi fines IndusInd Bank Rs 2 crore over disclosure lapses | INDUSINDBK | negative | regulator penalty |
| BEL bags Rs 1,200 crore order from defence ministry | BEL | positive | order won |
| Maruti Suzuki sales flat in March; exports up 8% | MARUTI | neutral | mixed, no clear lean (add a note) |
| Should you buy Zomato after the 20% fall? | ETERNAL | neutral | a question; the fall is past context |
| Nifty ends higher led by HDFC Bank, Reliance; IT drags | HDFCBANK | positive | named as a leader of the rise |
| Tata Steel declares dividend of Rs 3.60 per share | TATASTEEL | neutral | ordinary dividend |
| NTPC Green Energy IPO subscribed 2.5 times | NTPC | skip | wrong company (note it) |

## How we label

1. Copy the sample and keep your copy to yourself until both are finished:
   `cp labels/infinews_sample.csv labels/infinews_<yourname>.csv`
2. Fill in `label` (and `notes` when useful). Don't change any other column.
3. Don't discuss headlines with each other until both files are done, and don't change a label after seeing the other person's.
4. Take a break every 50 or so; tired labelling drifts.
5. When both are done, commit both files together. Person 1 computes kappa on all rows and again without the templated results lines; then we talk through the disagreements and agree a final label for each.
