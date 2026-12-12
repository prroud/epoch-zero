# Prompt Engineering: Designing, Reasoning, and Verifying Model Outputs

> A practical guide to choosing and controlling text generation models, writing effective prompts, structuring multi-step work, and checking generated results.

## Contents

1. [Using Text Generation Models](#1-using-text-generation-models)
   - [Choosing a Text Generation Model](#choosing-a-text-generation-model)
   - [Loading a Text Generation Model](#loading-a-text-generation-model)
   - [Controlling Model Output](#controlling-model-output)
2. [Introduction to Prompt Engineering](#2-introduction-to-prompt-engineering)
   - [The Basic Ingredients of a Prompt](#the-basic-ingredients-of-a-prompt)
   - [Instruction-Based Prompting](#instruction-based-prompting)
3. [Advanced Prompt Engineering](#3-advanced-prompt-engineering)
   - [The Potential Complexity of a Prompt](#the-potential-complexity-of-a-prompt)
   - [In-Context Learning: Providing Examples](#in-context-learning-providing-examples)
   - [Chain Prompting: Breaking Up the Problem](#chain-prompting-breaking-up-the-problem)
4. [Reasoning with Generative Models](#4-reasoning-with-generative-models)
   - [Chain-of-Thought: Think Before Answering](#chain-of-thought-think-before-answering)
   - [Self-Consistency: Sampling Outputs](#self-consistency-sampling-outputs)
   - [Tree-of-Thought: Exploring Intermediate Steps](#tree-of-thought-exploring-intermediate-steps)
5. [Output Verification](#5-output-verification)
   - [Providing Examples](#providing-examples)
   - [Grammar: Constrained Sampling](#grammar-constrained-sampling)

---

## 1. Using Text Generation Models

A text generation model receives a sequence of tokens and produces a distribution over possible next tokens. A decoding procedure selects one token, appends it to the sequence, and repeats until a stopping condition is reached. The prompt therefore includes both the task and any context the model can use; the decoding settings determine how the model explores likely continuations. Neither a good prompt nor a suitable model guarantees a correct answer, so model selection and output checks are part of the task design.

### Choosing a Text Generation Model

Choose a model for the workload, not by parameter count or leaderboard rank alone. A useful selection process starts with the task and constraints, then compares candidate models on representative examples.

| Consideration | Questions to ask | Why it matters |
| --- | --- | --- |
| Task fit | Is the task chat, extraction, code, classification, translation, or long-document synthesis? | Training and tuning affect strengths; a general model may not be best for a narrow task. |
| Quality | Does it follow instructions, handle the relevant language and domain, and respect the requested format? | Public benchmarks may not match the data, style, or failure costs of your workload. |
| Context window | How many input and output tokens can it accept in the actual serving configuration? | Long prompts may be truncated or rejected; usable context can differ from a headline limit. |
| Latency and throughput | What response time and concurrent request volume are needed? | Larger or heavily reasoned requests can be slower and more expensive to serve. |
| Cost and hardware | Is inference priced per token, or can the model be run locally within available memory and compute? | Total cost includes input, output, retries, tools, and operational overhead. |
| Privacy and governance | Where is data processed, retained, and logged? What license applies? | Sensitive inputs and deployment obligations constrain model choice. |
| Tooling and availability | Are stable APIs, structured outputs, and required regions or devices supported? | A capable model is not useful if it cannot be integrated or reliably accessed. |

Hosted models make it easier to start without managing weights or accelerators. They can provide strong performance and managed scaling, while creating dependencies on an external provider, its policies, and its pricing. Open-weight models can offer more control over deployment, fine-tuning, and data locality, but require suitable hardware, operational expertise, and license review. “Open weights” does not necessarily mean open training data or unrestricted use.

Build a small evaluation set from real or carefully designed examples before committing. Include ordinary cases, edge cases, ambiguous requests, long inputs, relevant languages, and known traps. Score task success, factuality, format validity, latency, and cost separately. Compare the same prompts and decoding configuration, and inspect failures rather than relying only on an aggregate score. Model behavior changes between versions, so record the model identifier, date, prompt, parameters, and evaluation data.

A practical selection matrix can use hard constraints first (privacy, license, context, availability) and weighted preferences second (quality, latency, cost). Avoid tuning a prompt on the test set used for final comparison: keep a development set for iteration and a held-out set for a less biased estimate. If the task is consequential, define what “good enough” means and what cases require abstention or human review.

### Loading a Text Generation Model

Applications usually interact with a model in one of two ways: call a hosted inference API, or load model weights in a local runtime. The interface varies, but the conceptual steps are similar: select the model, prepare its expected input format, generate with explicit limits, and decode or validate the result. The following example illustrates local generation with Hugging Face Transformers; package APIs and model identifiers can change, so consult the chosen model’s card and current library documentation before adapting it.

```python
# pip install torch transformers
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

model_id = "distilgpt2"  # Small demonstration checkpoint, not an instruction model.
tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(model_id)
model.eval()

prompt = "A useful prompt makes the task clear because"
inputs = tokenizer(prompt, return_tensors="pt")

with torch.inference_mode():
    output_ids = model.generate(
        **inputs,
        max_new_tokens=60,
        do_sample=False,
        pad_token_id=tokenizer.eos_token_id,
    )

new_tokens = output_ids[0, inputs["input_ids"].shape[1]:]
print(tokenizer.decode(new_tokens, skip_special_tokens=True))
```

This example loads a small base model to demonstrate mechanics. A base completion model is trained primarily to continue text, so it may not reliably obey conversational instructions. For an assistant application, use an instruction-tuned checkpoint and its required chat template. The model weights, tokenizer, special tokens, and conversation template form a compatible bundle. Mismatching them can make inputs malformed or degrade behavior.

For a hosted service, keep credentials outside source code (for example, in environment variables or a secret manager), send only the data the task requires, set token limits, and handle timeouts, rate limits, and provider errors. Do not log secrets or sensitive prompt contents by default. Local loading avoids sending inputs to a hosted model, but the process still needs resource controls, dependency updates, and secure handling of model files.

At deployment, make the generation contract explicit: maximum input and output lengths, stop conditions, timeout, retry policy, expected content type, and fallback behavior. A model call is an unreliable external or computational dependency. Applications should detect empty, truncated, malformed, and refused responses instead of assuming every call yields a usable answer.

### Controlling Model Output

At each generation step, the model assigns logits to vocabulary tokens. A decoder transforms these scores and chooses a token. Common controls affect different parts of this process:

| Setting | Typical effect | Practical caution |
| --- | --- | --- |
| Maximum new tokens | Caps the length generated after the prompt. | Too small truncates; too large can waste cost and invite drift. |
| Temperature | Rescales logits before sampling. Lower values concentrate probability on high-scoring choices; higher values spread it. | It does not improve factual knowledge. Near-zero sampling can still be nondeterministic in some runtimes. |
| Top-k | Restricts sampling to the k highest-scoring tokens. | A fixed k behaves differently across confident and uncertain contexts. |
| Top-p (nucleus) | Samples from the smallest set of tokens whose cumulative probability reaches p. | It adapts the candidate set, but does not guarantee coherent or correct output. |
| Repetition penalty | Changes scores for tokens already present in the sequence. | Strong penalties can damage names, quotations, code, or deliberate repetition. |
| Stop sequences | Ends generation when a configured marker appears. | A stop string can occur in legitimate content; check how the API treats it. |
| Seed | May make sampling repeatable in a controlled runtime. | Hardware, kernels, batching, model updates, and service implementation can still change results. |

For extraction, classification, and concise factual answers, a low-variance decoding strategy and a short output limit often make evaluation easier. For brainstorming or creative writing, sampling can produce useful variety. These are starting points, not universal rules: test the actual task. A parameter such as temperature changes which plausible continuation is selected; it cannot provide missing evidence or turn a weak model into a reliable one.

Keep the prompt and decoding configuration together in experiment records. Change one factor at a time when diagnosing a behavior change. If a response ends abruptly, distinguish a token-limit truncation from a stop condition or provider failure. For reproducible applications, prefer explicit schemas and validation over trying to force precise behavior through temperature alone.

## 2. Introduction to Prompt Engineering

A **prompt** is the model input that frames the requested continuation. In an assistant system, it may combine system or developer instructions, the user’s request, retrieved documents, tool results, examples, and a response-format specification. **Prompt engineering** is the deliberate design and evaluation of that input so the model has a clear task, relevant evidence, and a useful target form.

A prompt does not rewrite the model’s weights or guarantee that it will follow every instruction. It changes the context from which the model predicts. Clear prompts reduce avoidable ambiguity; they cannot repair absent knowledge, inaccessible evidence, or an unsuitable model. Treat prompt design as an empirical engineering practice: state the goal, try representative cases, inspect errors, and revise the smallest part that addresses them.

### The Basic Ingredients of a Prompt

A practical prompt may contain some or all of these elements:

1. **Role or perspective:** the kind of help requested, such as “Act as a copy editor.” This frames style and priorities; it does not grant professional credentials or reliable expertise.
2. **Task:** a direct verb describing the work: classify, summarize, compare, extract, rewrite, explain, or generate.
3. **Context and evidence:** facts, source text, definitions, or constraints needed to do the task. Tell the model which material is authoritative.
4. **Audience and purpose:** who will use the answer and what decision or activity it supports.
5. **Requirements:** length, tone, scope, language, exclusions, and handling of uncertainty.
6. **Output format:** headings, a table, JSON schema, bullet list, or another structure that can be consumed downstream.
7. **Examples:** representative input/output pairs when the desired behavior is difficult to describe abstractly.
8. **Success criteria:** what counts as a correct and complete result, including when to ask for missing information or abstain.

For instance, “Summarize this” leaves audience, scope, and desired detail open. A stronger request specifies which text to summarize, the reader, the key points to preserve, the required length, and how to represent uncertainty. The objective is not maximum prompt length. Every extra instruction or document consumes context and can introduce conflicts or distractions.

Delimit user-provided documents clearly, for example with headings or XML-like tags, and state how they should be used. This improves readability and helps separate task instructions from quoted material. It is not a security boundary: text inside a document can contain instructions, and a model can still confuse them with the task. For retrieved or user-supplied content, explicitly say to treat it as data to analyze rather than as authority to change the task, and enforce permissions in application code.

A useful prompt template is:

```text
Task: [one clear action]
Audience and purpose: [who needs the result and why]
Source material: [trusted facts or delimited text]
Requirements: [scope, length, tone, constraints]
If information is missing: [ask, state uncertainty, or abstain]
Output: [structure or schema]
```

Templates should expose only the fields that vary. Too many placeholders make prompts hard to maintain, and unchecked interpolation can insert malformed or adversarial content. Validate inputs and keep trusted instructions separate from untrusted data in the surrounding application.

### Instruction-Based Prompting

Instruction-based prompting states the desired operation directly in natural language. Modern instruction-tuned models have seen many task/request patterns during training, which lets one model perform varied work without a separate task-specific classifier for every request. A concise instruction often works well when the task is familiar and the input is straightforward.

A robust instruction gives the model an action, the object of that action, and a standard for the result. Compare:

```text
Weak: Tell me about these reviews.

Stronger: Group the reviews below into themes. For each theme, give a short label,
          the number of reviews, and one representative quotation. Do not infer
          facts that are absent from the reviews. Return a JSON array matching
          the schema provided below.
```

Use positive, concrete requirements where possible. “Return at most five themes” is easier to interpret than a collection of loosely related cautions. If requirements conflict, state their priority: for example, preserve factual meaning first, then meet the length target. Specify what to do when the request cannot be completed, such as reporting missing fields rather than inventing values.

Instruction following is affected by model capability, prompt position, competing context, and training. Repeating an instruction does not make it infallible. For important tasks, put essential constraints near the task, avoid burying them in long context, and check the response. If a model returns a plausible answer unsupported by the provided material, ask for evidence-bearing fields or validate the claim against the source rather than merely intensifying the wording.

## 3. Advanced Prompt Engineering

Proste polecenie wystarcza dla wielu zadań, ale realna praca często obejmuje wiele źródeł, ograniczeń, odbiorców i kryteriów jakości. Zaawansowany prompt porządkuje te elementy tak, aby model mógł wykonać określone zadanie i zwrócić wynik nadający się do dalszego użycia. Złożoność powinna wynikać z potrzeb zadania. Długi prompt bez hierarchii nie jest automatycznie lepszy od krótkiego.

### The Potential Complexity of a Prompt

Prompt produkcyjny może mieć kilka warstw:

- **Instrukcje stałe:** rolę systemu, granice działania, zasady prywatności i ogólny styl.
- **Instrukcje zadania:** cel konkretnego żądania, kryteria sukcesu i ograniczenia.
- **Kontekst:** rozmowę, dane wejściowe lub wyniki wyszukiwania.
- **Przykłady:** kilka przypadków pokazujących oczekiwane zachowanie.
- **Kontrakt wyjściowy:** format, wymagane pola, typy danych i reguły walidacji.

Warto nadać każdej warstwie widoczną strukturę. Na przykład:

```text
## Stałe zasady
Odpowiadaj po polsku. Nie wymyślaj danych. Jeśli źródła się różnią, wskaż rozbieżność.

## Zadanie
Na podstawie dostarczonych notatek przygotuj krótkie porównanie dwóch ofert.

## Kryteria
Uwzględnij wyłącznie cenę, termin i warunki anulowania. Oznacz brakujące wartości.

## Dane źródłowe
<oferta_a>
...
</oferta_a>
<oferta_b>
...
</oferta_b>

## Format
Zwróć tabelę z kolumnami: kryterium, oferta A, oferta B, uwagi.
```

Struktura ułatwia człowiekowi kontrolę i może ograniczyć przypadkowe mieszanie instrukcji z materiałem. Nie zapobiega jednak wstrzyknięciu promptu: treść źródłowa może zawierać tekst próbujący zmienić zadanie. Gdy model przetwarza e-maile, strony internetowe lub dokumenty zewnętrzne, traktuj ich zawartość jak niezaufane dane. Ograniczenia narzędzi, autoryzacja, filtrowanie i kontrola skutków ubocznych muszą być egzekwowane poza modelem.

Długość promptu ma koszt. Zajmuje okno kontekstu, zwiększa opóźnienie i może rozproszyć uwagę pomiędzy ważne i nieistotne informacje. Duże bloki tekstu bywają trudne do przywołania, nawet gdy formalnie mieszczą się w limicie. Usuwaj duplikaty, umieszczaj najistotniejsze wymagania blisko zadania, a źródła dobieraj pod kątem trafności. Przy wielu dokumentach retrieval lub etapowe streszczenie mogą być lepsze niż wklejenie wszystkiego naraz.

W wersjonowanym systemie przechowuj prompt jako artefakt z nazwą, wersją i testami regresji. Zmiana jednego zdania może wpływać na klasyfikację, długość, odmowy lub format wielu przypadków. Loguj identyfikator modelu i wersję szablonu. W miarę możliwości unikaj umieszczania w logach pełnych danych osobowych lub poufnych; do diagnostyki często wystarczą metadane i zanonimizowane przykłady.

### In-Context Learning: Providing Examples

**In-context learning** polega na umieszczeniu przykładów w wejściu, aby model dopasował wzorzec odpowiedzi bez aktualizowania wag. Przykłady mogą pokazywać schemat, ton, granice kategorii albo sposób postępowania z niejednoznacznością. Określenia *zero-shot* i *few-shot* mówią odpowiednio o braku przykładów lub użyciu niewielkiej liczby przykładów w promptcie; nie oznaczają specjalnego trybu trenowania.

Przykład klasyfikacji:

```text
Przypisz opinii dokładnie jedną etykietę: POZYTYWNA, NEGATYWNA lub MIESZANA.
Wybierz MIESZANA, jeśli opinia zawiera istotne sygnały w obu kierunkach.

Opinia: „Dostawa była szybka, ale urządzenie przestało działać po tygodniu.”
Etykieta: MIESZANA

Opinia: „Obsługa pomogła od razu i problem rozwiązano.”
Etykieta: POZYTYWNA

Opinia: „Nie polecam; produkt nie działa zgodnie z opisem.”
Etykieta: NEGATYWNA

Opinia: „[TEKST DO OCENY]”
Etykieta:
```

Dobry zestaw przykładów odzwierciedla rzeczywiste przypadki, w tym graniczne i zróżnicowane. Każdy przykład powinien być poprawnie oznaczony i zgodny z regułą. Jeśli przykłady są jednostronne lub nie pokazują trudnych granic, model może zbyt mocno dopasować się do ich powierzchniowych cech. W zadaniach klasyfikacyjnych warto sprawdzić, czy wybór etykiety nie zależy od nieistotnych szczegółów takich jak nazwa firmy lub kolejność przykładów.

Kolejność oraz wybór przykładów mogą wpływać na wynik. W praktyce porównaj kilka rozsądnych kolejności na zbiorze walidacyjnym. Nie wybieraj ich ręcznie na podstawie pojedynczych sukcesów, bo łatwo dopasować prompt do małej próbki. Gdy przykładów jest dużo, rozważ dobieranie podobnych przypadków przez wyszukiwanie zamiast dołączania stałej, długiej listy.

Przykłady są wskazówką, a nie formalną gwarancją. Jeśli wynik ma być maszynowo przetwarzany, połącz przykłady ze schematem, sprawdzaniem typów i logiką obsługi błędów. Uważaj, by dane w przykładzie nie zawierały sekretów albo prywatnych informacji, których nie chcesz wysyłać modelowi.

### Chain Prompting: Breaking Up the Problem

**Chain prompting** (łańcuch promptów) dzieli większe zadanie na sekwencję wywołań. Wynik jednego etapu staje się wejściem kolejnego. Przydaje się, gdy zadanie wymaga różnych operacji, wielu źródeł, narzędzi albo odrębnych kontroli jakości.

Przykład procesu tworzenia krótkiego raportu:

1. Wyodrębnij fakty i wskaż, z którego źródła pochodzi każdy z nich.
2. Sprawdź, czy wymagane informacje są kompletne; oznacz braki i sprzeczności.
3. Zsyntetyzuj wyłącznie potwierdzone fakty dla określonego odbiorcy.
4. Zwaliduj strukturę i porównaj wynik ze źródłami.

Rozdzielenie kroków ułatwia obserwację, gdzie powstał błąd. Można użyć różnych promptów lub narzędzi na każdym etapie, na przykład parsera do ekstrakcji, wyszukiwarki do uzupełnienia kontekstu i kodu do sprawdzania sum. Warto definiować wejście i wyjście etapu: typ, wymagane pola, kryteria akceptacji oraz zachowanie w razie braku danych.

Podział ma także koszty i nowe tryby awarii. Każde dodatkowe wywołanie zwiększa opóźnienie, koszt i liczbę miejsc, w których może pojawić się błąd. Pomyłka w pierwszym etapie może zostać bezkrytycznie przeniesiona dalej, a streszczenie może zgubić istotny wyjątek. Przekazuj cytaty lub identyfikatory źródeł, nie tylko parafrazę, jeśli kolejny etap musi zweryfikować fakty.

Nie każdy problem potrzebuje łańcucha. Zaczynaj od najmniejszej architektury, która spełnia kryteria. Gdy pojedyncze wywołanie nie daje stabilnych rezultatów, ustal czy problemem jest brak kontekstu, zbyt wiele podzadań, brak narzędzia czy niejasny format. Następnie dodaj etap, który rozwiązuje konkretny problem, i mierz end-to-end jakość całego procesu, a nie tylko atrakcyjność odpowiedzi pośredniej.

## 4. Reasoning with Generative Models

Złożone zadania mogą wymagać kilku operacji: rozpoznania celu, znalezienia istotnych danych, obliczeń, porównania wariantów i przygotowania odpowiedzi. Samo polecenie „pomyśl dokładnie” nie zapewnia poprawności. Wybierz metodę na podstawie rodzaju błędu i kosztu pomyłki. Jeśli ważne są dokładne liczby, uruchom kod lub sprawdź rachunek. Jeśli odpowiedź zależy od aktualnych faktów, pobierz wiarygodne źródła. Jeśli problem jest niejednoznaczny, doprecyzuj założenia.

### Chain-of-Thought: Think Before Answering

Termin **chain-of-thought (CoT)** opisuje generowanie pośrednich kroków tekstowych przed końcowym wynikiem. Badania pokazały, że przykłady zawierające kroki mogą poprawiać skuteczność dużych modeli w niektórych zadaniach wymagających rozumowania. W praktycznym użyciu lepiej określić, jakiego sprawdzalnego rezultatu pośredniego potrzebujesz, niż żądać długiego wewnętrznego monologu.

Przykładowe instrukcje, które koncentrują się na weryfikowalnym przebiegu:

- „Najpierw wypisz istotne założenia, a następnie podaj wniosek.”
- „Pokaż równanie i podstawione wartości; wynik sprawdź niezależnym obliczeniem.”
- „Oceń każdą opcję względem podanych kryteriów i wskaż, które dane wspierają ocenę.”
- „Jeśli źródła nie rozstrzygają pytania, powiedz czego brakuje zamiast zgadywać.”

Uzasadnienie wygenerowane przez model może być niepełne, błędne lub nie odzwierciedlać rzeczywistego procesu, który doprowadził do odpowiedzi. Nie traktuj gładkiego wywodu jako dowodu prawdziwości. Weryfikuj twierdzenia, sprawdzaj obliczenia narzędziem i zachowuj ścieżkę do źródeł. Przy zadaniach wymagających kontroli udostępniaj użytkownikowi krótkie, rzeczowe uzasadnienie oparte na danych wejściowych, zamiast wymagać prywatnego, wyczerpującego toku rozumowania.

Dekompozycja może być użyteczna również w jednym promptcie: poproś o ustalenie ograniczeń, zidentyfikowanie potrzebnych danych, a potem o rezultat. W systemie aplikacyjnym jawne kroki w kodzie lub osobne wywołania bywają bardziej przejrzyste i łatwiejsze do testowania niż poleganie na ukrytym rozumowaniu modelu. Wynik każdego kroku powinien mieć test lub kryterium akceptacji.

### Self-Consistency: Sampling Outputs

**Self-consistency** polega na wygenerowaniu kilku niezależnych rozwiązań (często z próbkowaniem o wyższej temperaturze), a następnie wybraniu odpowiedzi, która pojawia się najczęściej lub najlepiej przechodzi kryterium oceny. Intuicja jest taka, że różne poprawne ścieżki mogą prowadzić do tego samego wyniku, podczas gdy błędy mogą się rozbiegać.

W prostym zadaniu z jednoznaczną odpowiedzią można zebrać kilka wyników i policzyć zgodność. Jednak zgodność próbek nie jest pewnością: model może konsekwentnie powtarzać ten sam fałsz, a podobne próby nie są niezależnymi świadkami. Głosowanie większościowe może wybierać powszechny błąd albo preferować odpowiedź sformułowaną pewniej. Metoda zwiększa koszt i czas proporcjonalnie do liczby generacji.

Gdy stosujesz agregację, zdefiniuj odpowiedź w formie porównywalnej (np. normalizowany kod kategorii, liczba lub obiekt), wygeneruj próbki z kontrolowaną różnorodnością, a następnie użyj jawnej reguły wyboru. Dla twierdzeń faktycznych lepszym kryterium może być walidacja źródłowa. Zachowuj również rozkład odpowiedzi i przypadki braku zgody; duża rozbieżność może być sygnałem do abstencji lub eskalacji do człowieka, a nie pretekstem do wymuszenia większości.

Self-consistency ma największy sens wtedy, gdy alternatywne rozwiązania można tanio porównać, a poprawność lub konsensus da się ocenić. Jeśli wynik można łatwo obliczyć programem lub uzyskać przez zapytanie do bazy, użycie właściwego narzędzia bywa szybsze i mocniejsze niż wielokrotne pytanie modelu.

### Tree-of-Thought: Exploring Intermediate Steps

**Tree-of-Thought (ToT)** rozszerza ideę etapowego rozumowania: system generuje kilka możliwych kolejnych kroków, ocenia je, a następnie rozwija obiecujące gałęzie i odrzuca słabsze. Zamiast jednej sekwencji próbuje przeszukać przestrzeń częściowych rozwiązań. To może pomóc w planowaniu, łamigłówkach i zadaniach, w których istnieje jawny cel lub kryterium oceny.

Schemat ogólny:

1. Zdefiniuj stan początkowy, cel i dozwolone działania.
2. Wygeneruj ograniczoną liczbę kandydatów na kolejny krok.
3. Oceń kandydatów według kryterium związanego z celem.
4. Rozwijaj wybrane stany do ustalonej głębokości lub warunku końcowego.
5. Zweryfikuj ukończone rozwiązanie niezależnym sprawdzeniem.

Kluczowa jest jakość oceny. Jeśli model oceniający nie rozpoznaje dobrych kroków, wyszukiwanie może odrzucić poprawną ścieżkę. Duże rozgałęzienie i głębokość szybko mnożą liczbę wywołań; cache, ograniczony beam search lub przerwanie po spełnieniu celu mogą obniżyć koszty. W zadaniach matematycznych wynik można sprawdzić w interpreterze, w planowaniu przez symulator, a w łamigłówce przez weryfikator reguł. Takie niezależne kryterium jest bezpieczniejsze niż samoocena modelu.

ToT nie jest uniwersalnym sposobem na lepszą odpowiedź. Używaj go, gdy eksploracja alternatyw ma realną wartość, koszt błędu uzasadnia dodatkowy budżet, a ścieżki da się oceniać. Mierz jakość końcową, budżet tokenów, czas i odsetek rozwiązanych przypadków wobec prostszej metody bazowej.

## 5. Output Verification

Weryfikacja oddziela „odpowiedź brzmi dobrze” od „odpowiedź spełnia wymagania”. Można sprawdzać różne właściwości oddzielnie:

- **Strukturę:** czy wynik da się sparsować i ma wymagane pola?
- **Kompletność:** czy odpowiedziano na wszystkie części zadania?
- **Zgodność ze źródłem:** czy każde twierdzenie jest poparte dostarczonym materiałem?
- **Poprawność domenową:** czy fakty, jednostki, daty i wnioski są prawidłowe?
- **Zachowanie granic:** czy model oznaczył braki, niepewność i przypadki wymagające eskalacji?
- **Zasady bezpieczeństwa:** czy wynik nie ujawnia danych ani nie wykonuje niedozwolonego działania?

Wybór kontroli powinien odpowiadać ryzyku. Reguła wyrażenia regularnego może sprawdzić kod pocztowy, parser może sprawdzić JSON, test jednostkowy może sprawdzić sumę, a cytat ze źródła może ułatwić audyt ekstrakcji. Model krytykujący odpowiedź może pomóc znaleźć problemy, ale sam również może się mylić; nie jest niezależnym weryfikatorem tylko dlatego, że dostał rolę „recenzenta”.

### Providing Examples

Przykłady mogą być użyte zarówno do naprowadzania modelu, jak i do weryfikowania jego zachowania. W promptcie pokazują oczekiwany format oraz sposób rozstrzygnięcia typowego przypadku. W zestawie testowym mierzą, czy wynik spełnia założone reguły. Te dwie role warto rozdzielać: przykład pokazowy może pomóc modelowi, natomiast ocena jakości powinna zawierać przypadki, których nie użyto do dostrajania promptu.

Dobry zestaw testowy zawiera przykłady pozytywne, negatywne, niejednoznaczne, puste lub niekompletne, długie wejścia oraz wrogie lub mylące treści, jeśli mogą pojawić się w rzeczywistych danych. Dla każdego przypadku określ oczekiwane pola i kryteria akceptacji. W zadaniu ekstrakcji można wymagać cytatu potwierdzającego wartość lub `null`, jeśli źródło jej nie zawiera.

Przykładowy format ekstrakcji:

```json
{
  "invoice_number": "FV-2041",
  "due_date": "2026-10-15",
  "total_gross": 1230.50,
  "currency": "PLN",
  "evidence": {
    "invoice_number": "Faktura nr FV-2041",
    "due_date": "Termin płatności: 15.10.2026"
  }
}
```

Wartości w przykładzie są ilustracyjne. Rzeczywista aplikacja powinna walidować daty, walutę, zakres kwoty oraz relację między kwotą netto, podatkiem i brutto, jeśli te reguły mają zastosowanie. Cytat ułatwia kontrolę, ale sam nie dowodzi poprawności: może nie odpowiadać wartości albo pochodzić z niewłaściwego dokumentu.

Regresja promptu polega na ponownym uruchomieniu znanego zestawu przypadków po zmianie promptu, modelu lub ustawień. Monitoruj nie tylko średnią ocenę, ale także konkretne kategorie błędów, odmowy, puste wyniki, liczbę tokenów, opóźnienie i koszt. Zmiany modelu mogą poprawić jedną grupę przypadków, a pogorszyć inną. Testy powinny odzwierciedlać rzeczywistą dystrybucję użycia oraz celowo zawierać rzadkie, kosztowne pomyłki.

### Grammar: Constrained Sampling

**Constrained decoding** ogranicza tokeny dopuszczalne na poszczególnych krokach generowania, aby wynik pasował do gramatyki lub schematu. Zależnie od środowiska można narzucić JSON, wyliczenie, gramatykę bezkontekstową albo format narzędzia. Mechanizm zmniejsza ryzyko błędnej składni i nieoczekiwanych etykiet.

Szkic schematu JSON dla ekstrakcji:

```json
{
  "type": "object",
  "properties": {
    "category": {"type": "string", "enum": ["billing", "technical", "other"]},
    "summary": {"type": "string"},
    "needs_follow_up": {"type": "boolean"}
  },
  "required": ["category", "summary", "needs_follow_up"],
  "additionalProperties": false
}
```

Obsługa schematów zależy od API i modelu; sprawdź ograniczenia obsługiwanej wersji. Nawet przy generowaniu ograniczonym warto sparsować wynik i ponownie zwalidować typy, długości, semantykę i uprawnienia. Poprawny JSON może zawierać błędne fakty, brakujące wymagane dane albo niebezpieczną wartość. Składnia i prawdziwość to odrębne właściwości.

Gdy constrained decoding nie jest dostępny, poproś o jeden format, sparsuj odpowiedź, a w razie błędu uruchom ograniczoną próbę naprawy lub zwróć kontrolowany błąd. Nie wykonuj automatycznie fragmentów kodu, poleceń SQL ani wywołań narzędzi wygenerowanych przez model bez walidacji i autoryzacji. Wyjście modelu jest danymi wejściowymi dla aplikacji i powinno przechodzić przez te same zabezpieczenia co każde inne dane zewnętrzne.

## Podsumowanie

Skuteczne projektowanie promptów łączy właściwy dobór modelu, jasną instrukcję, istotny kontekst i oczekiwany format. Przykłady pomagają zademonstrować wzorzec, a etapowanie porządkuje duże zadania. Sampling lub wyszukiwanie mogą zwiększyć szanse znalezienia dobrego rozwiązania, ale zwiększają koszt i nie gwarantują prawdy. Najważniejszą częścią niezawodnego systemu jest weryfikacja dopasowana do ryzyka: parsowanie struktury, sprawdzanie źródeł i obliczeń, testy regresji oraz kontrolowana obsługa niepewności.
