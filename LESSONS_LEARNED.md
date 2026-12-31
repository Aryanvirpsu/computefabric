# Lessons learned

For the next attempt at foundational technology. Each lesson names what happened here. The rules are our judgement, drawn from one project.

## 1. Choose problems that grow with technology

**What happened.** We chose to avoid arithmetic, the thing hardware improves fastest. Moving to a GPU cut a product from 593 to 41 ms and
erased the benefit.

- Ask: *if computing were ten times faster and free, would this problem be bigger or smaller?*
- Look for what abundance makes scarce. Candidates, untested: checking correctness, moving data, energy, trust, human attention.
- Write down the trend you rely on, and what would show that it has reversed.

## 2. Tell a primitive from an optimization

**What happened.** We called it a primitive. It gave the same answers sooner, sometimes, and `A(B + UVᵀ)` turned out to be the distributive law
plus a cache.

| A primitive | An optimization |
|---|---|
| Makes something possible, or changes what people build | Makes something existing cheaper |
| Useful even at equal speed | Worthless at equal speed |
| Others build on it without knowing how it works | An expert can replace it with a few lines |
| Works across fields unchanged | Needs new rules for each field |

An optimization can still be worth building. It must then win on price, and be judged that way from the first day.

## 3. Study prior art before building

**What happened.** LIMA had automatic partial reuse in 2021. We read parts of it during EXP-01, could not open the MEMPHIS paper, and
still built the engine. When we turned to knowledge transfer, a 2011 IBM paper already had the central idea.

- Search for the *problem* in every field that has it, not for your own words. Ours was called incremental maintenance, lineage, downdating
  and proof reuse.
- Read the closest three papers in full, and **run the closest system** on your example before writing an engine.
- Do not treat a rule that others lack as a gap. It may be missing because it is not worth having.
- Record how far each source was read. That habit worked here.

## 4. Test the economics first

**What happened.** Three experiments passed before we compared fetching a stored result with recomputing it on a GPU. That sum takes minutes, and would have
predicted the outcome.

1. Measure the cost of doing nothing clever, on the best hardware the user already has.
2. List every cost of the idea: finding, moving, checking, storing, and *failing*.
3. Multiply the saving by the honest chance that it occurs.
4. Assume the idea works perfectly. If a perfect version saves too little of the *whole job*, stop.
5. Ask who has the problem, and watch them have it. We never found one outside user.

## 5. Avoid gains that hardware will remove

**What happened.** Our CPU gains were real, and the GPU ran the same job faster with no cleverness.

- Compare against the *next* tier of hardware, not only the current one.
- Prefer results that are **small, slow to find and cheap to check**. Ours were large and quick to make.
- Prefer gains that change how work scales, or that avoid moving data. Be wary of constant-factor gains in arithmetic.

## 6. Use strong baselines, and stop early

**What happened.** The habits that protected us:

- Exact caching as a baseline took most of the apparent gain away in EXP-01.
- Hand-written code as a baseline showed what the engine was really worth.
- "Nothing to reuse" controls exposed the 49% cost of guessing.
- A suite frozen before testing gave an honest 67%.
- Random programs found wrong answers that written tests missed.

The habits that failed us:

- **Three PIVOTs in a row.** EXP-01 set a kill test: a real outside user's workload, compared with SystemDS. It was never run, and each stage went ahead without it. *A kill
  test that is not run before the next stage is not a kill test.*
- **Measuring on battery** inflated the first headline from about 14x to 25x.
- **Arithmetic avoided** was a flattering measure. Report time for the whole job, including startup.
- **Choosing our own workloads.** Even a frozen suite reflects its author.
- **Thin data for a headline.** "14% ahead including startup" rested on two repetitions, and an accuracy loss sat unmentioned in the raw data
  until the closing audit. Audit claims against raw data *before* publishing.

## Checklist for the next idea

Before writing an engine, all of these must be answered in writing:

- [ ] What becomes possible that is impossible now?
- [ ] Does the problem grow as computing gets faster?
- [ ] Which three systems are closest, and what happened when we ran one?
- [ ] What would a *perfect* version save on the whole job, on the best hardware available?
- [ ] Which real person has this problem, and what do they do today?
- [ ] What single result would make us stop, by what date, and who checks it?
- [ ] Is that test the *first* thing we will do?

If the answer to the last question is no, do not start.
