
# Fine-tuning a 12B Gemma Model for Legal Work: What Worked, What Did Not, and What It Cost Us

Gemma 4 12B is one of those releases that quietly changes what a small team can do. It runs locally on a 16GB laptop, it handles text, images, and audio through a single unified backbone, and you can fine-tune the whole thing in one pass. If you have not read up on the architecture yet, the [Google developer guide](https://developers.googleblog.com/gemma-4-12b-the-developer-guide/) and this excellent [visual walkthrough](https://newsletter.maartengrootendorst.com/p/a-visual-guide-to-gemma-4-12b) are the two places to start, and the [Labellerr guide](https://www.labellerr.com/blog/gemma-4-12b-run-locally-and-fine-tune/) covers running it locally.

But running a model and specializing a model are two different problems.

We wanted a model that behaves like a junior legal associate: reads contracts, answers questions about them, knows when to say "the document does not address that," and eventually drives an agentic editing tool. So we fine-tuned Gemma 4 12B on a proprietary corpus of legal question-answer pairs.

This post is the honest version of that journey. Not the "look how easy fine-tuning is" version, the version where I tell you exactly what fine-tuning bought us, where it fell flat on its face, and what it takes to actually put the result into a product. 

Here is the path we are going to walk:

1. How we fine-tuned the model.
2. Why bother fine-tuning at all, and what the evals actually showed.
3. The limitation you cannot design around: hallucination.
4. What breaks when you put the model inside an agentic SaaS.
5. Why all of this is still a lot of hands-on work, and the shortcut if you do not want to own the pipeline.

Let's get into it.

## Part 1: How We Fine-Tuned Gemma 4 12B

Before any code, the intuition. Fine-tuning a 12B model used to mean a multi-GPU cluster and a bad weekend. Two things changed that: QLoRA, which loads the model in 4-bit and trains only a thin set of adapter weights, and Unsloth, which makes that pipeline fast and memory-friendly on a single GPU. Gemma 4 12B adds a third gift. Because its architecture is encoder-free and unified (there are no separate frozen vision or audio encoders to co-tune, as the [visual guide](https://newsletter.maartengrootendorst.com/p/a-visual-guide-to-gemma-4-12b) explains), a single LoRA adapter naturally updates the entire token loop in one training pass.

The whole pipeline looks like this:
<img width="924" height="540" alt="01-training-pipeline" src="https://github.com/user-attachments/assets/fc5941c4-0797-4a78-959a-79592527a4b1" />


Let's take it step by step.

### Step 1: Load the base model in 4-bit
<img width="924" height="540" alt="02-qlora-adapters" src="https://github.com/user-attachments/assets/7a380d13-a0b0-4a94-ac4a-a658d53ef2df" />


QLoRA is the reason a 12B model fits on one card. You load the weights quantized to 4-bit, freeze them, and only train small low-rank adapters on top. Unsloth wraps this in a single call.

```python
from unsloth import FastModel

model, tokenizer = FastModel.from_pretrained(
    model_name="google/gemma-4-12B-it",
    max_seq_length=4096,
    load_in_4bit=True,
)
```

The base weights never move. That is the point. All the learning happens in the adapters we attach next.

### Step 2: Attach LoRA adapters to every projection
<img width="924" height="540" alt="03-lora-target-modules" src="https://github.com/user-attachments/assets/9b01deae-019b-43da-b68e-260893134c67" />

A LoRA adapter injects a pair of small trainable matrices next to a frozen weight matrix. The question is which matrices to attach to. We attach to all of them: the attention projections (query, key, value, output) and the feed-forward projections (gate, up, down). Skipping the feed-forward layers is a common way to save memory, but it also caps how much behavior you can actually change. We wanted maximum behavioral surface, so we adapted everything.

```python
from unsloth import FastModel

model = FastModel.get_peft_model(
    model,
    r=32,                # adapter rank
    lora_alpha=64,       # scaling, a common 2x-of-rank choice
    lora_dropout=0.05,
    bias="none",
    target_modules=[
        "q_proj", "k_proj", "v_proj", "o_proj",   # attention
        "gate_proj", "up_proj", "down_proj",      # feed-forward
    ],
    use_gradient_checkpointing="unsloth",
)
```

A rank of 32 with alpha 64 is a solid default for a domain-specialization run. Higher rank gives the adapter more capacity, which you want when you are teaching a genuinely new style rather than nudging one.

### Step 3: Format the data and mask the prompt

<img width="924" height="540" alt="04-response-only-masking" src="https://github.com/user-attachments/assets/6c595444-56fd-49da-8606-bf4eb1ac39b0" />

This is the step people get wrong, and it matters more than the hyperparameters.

Your training examples are conversations: a user turn (the question, plus whatever context you provide) and an assistant turn (the answer you want the model to imitate). You render them with the model's own chat template so the special turn markers line up with what the model saw in pre-training.

```python
def formatting(examples):
    texts = [
        tokenizer.apply_chat_template(convo, tokenize=False, add_generation_prompt=False)
        for convo in examples["messages"]
    ]
    return {"text": texts}
```

Now the important part. If you compute the loss over the entire sequence, the model spends half its training budget learning to predict the questions, which you do not care about. You only want it to learn the answers. So you mask the prompt tokens and train on the response only. Unsloth ships a helper for exactly this, and you point it at the turn markers Gemma 4 uses.

```python
from unsloth.chat_templates import train_on_responses_only

trainer = train_on_responses_only(
    trainer,
    instruction_part="<|turn>user\n",
    response_part="<|turn>model\n",
)
```

One gotcha: Gemma 4 changed its turn markers from earlier Gemma generations. If you copy an old snippet with the wrong markers, the masking silently matches nothing, every label gets masked, and you train on zero tokens. Always assert that at least one example has unmasked labels before you kick off a long run.

### Step 4: Configure the trainer

With the data prepared, the trainer itself is unremarkable, which is how you want it. We used TRL's `SFTTrainer` with representative settings: three epochs, a learning rate around 2e-4, bf16, the 8-bit Adam optimizer to save memory, and a short warmup.

```python
from trl import SFTConfig, SFTTrainer

args = SFTConfig(
    output_dir="outputs/adapter",
    max_length=4096,
    per_device_train_batch_size=8,
    gradient_accumulation_steps=4,
    num_train_epochs=3,
    learning_rate=2e-4,
    warmup_ratio=0.05,
    weight_decay=0.01,
    lr_scheduler_type="linear",
    optim="adamw_8bit",
    bf16=True,
    eval_strategy="epoch",
)

trainer = SFTTrainer(
    model=model,
    processing_class=tokenizer,
    train_dataset=train_ds,
    eval_dataset=val_ds,
    args=args,
)
```

### Step 5: Do not let your data leak
<img width="924" height="540" alt="05-grouped-vs-leaky-split" src="https://github.com/user-attachments/assets/2d8ca392-ad31-4598-8319-4a96c2b5dcc1" />

Here is a trap that will quietly inflate every number you report. If your dataset has multiple question-answer pairs derived from the same source document, and you split train and validation randomly, then paraphrases of the same underlying text end up on both sides of the split. Your validation score then measures memorization, not generalization, and you will not find out until production.

The fix is a grouped split. Group every example by its source document, then assign whole groups to train or validation. No document ever straddles the split.

```python
from sklearn.model_selection import GroupShuffleSplit

splitter = GroupShuffleSplit(n_splits=1, test_size=0.10, random_state=3407)
train_idx, val_idx = next(splitter.split(examples, groups=source_doc_ids))
```

This one change is the difference between an eval you can trust and one you cannot.

### Step 6: Merge and serve

After training you have an adapter, not a model. For serving, you merge the adapter back into the base weights at 16-bit precision, which gives you a standalone model that any inference engine can load, then you serve it with vLLM.

```python
model.save_pretrained_merged("outputs/merged-model", tokenizer, save_method="merged_16bit")
```

```bash
vllm serve outputs/merged-model --served-model-name my-legal-model
```

That is the entire training pipeline. On a single modern GPU it is a few hours, not a few days. Which raises the obvious question.

## Part 2: Why Fine-Tune At All?

Gemma 4 12B is already good. It has clearly read a lot of contracts during pre-training, it knows what an indemnity clause is, it can write in a lawyerly register. So what does fine-tuning actually add that a good prompt does not?

Two things showed up clearly in our evals, and neither is the thing people usually expect.

### Win one: it learns when to refuse

The most valuable behavior we trained was not answering. It was declining to answer.

In legal work, a confident wrong answer is worse than no answer. If you ask a model whether a contract requires shareholder approval and the contract simply does not address that, the right response is "the agreement does not address that," not a plausible-sounding invention. We deliberately trained the model on questions whose honest answer is "not stated," and it learned the behavior well. On held-out unanswerable questions, it produced appropriate, grounded refusals essentially all of the time, with no fabrication.

The interesting part is how this compares to frontier general-purpose models on the same out-of-scope questions. We ran the identical prompts past a GPT-5.5-class model and a Claude-class model. The pattern was consistent:

- Our fine-tuned model gave a domain-shaped refusal: it said the document does not address the point, and then named what the document does cover.
- The frontier general model sometimes confidently fabricated a specific answer to a question the source could not support.
- The Claude-class model refused too, but with a generic "I cannot see the document you are referring to."

Read those three again, because the difference is the whole argument for fine-tuning here. A generic "I do not have the document" is technically safe but useless inside a product that does have the document. A confident fabrication is dangerous. A calibrated, domain-aware "not stated, but here is what is covered" is exactly what a junior associate should say. That behavior is not something you reliably get from prompting. It is something you train.

### Win two: give it the right context and correctness jumps

The second win only appears when you pair the model with retrieval. We evaluated the model two ways on the same held-out questions, judged by an LLM-as-judge rubric:

- Closed-book: the model gets the question and nothing else.
- RAG-oracle: the model gets the question plus the correct source passage.

The gap is dramatic. These numbers are approximate and directional, but the direction is the point:

<img width="924" height="540" alt="06-closedbook-vs-rag" src="https://github.com/user-attachments/assets/cb62082a-1967-4826-95f8-cc40a8cde1c3" />


Going from closed-book to RAG-oracle, hallucination fell from roughly 100 percent to around 29 percent, the share of substantively correct answers rose from zero to about a third, and the average judged correctness climbed from about 1.2 to about 2.7 on a five-point scale. Same model, same questions. The only thing that changed was whether it had the relevant text in front of it.

That result is a signpost for the next section.

## Part 3: The Limitation You Cannot Design Around

Look at that closed-book column again. Roughly 100 percent hallucination. A judged score of about 1.2 out of 5. Without retrieval, the fine-tuned model made things up on essentially every answerable question.

I want to be very clear about this, because it is the most important lesson in the whole project: fine-tuning did not teach the model facts.

It is tempting to believe that if you train a model on thousands of question-answer pairs about your documents, it will absorb the contents of those documents. It will not, at least not reliably. What supervised fine-tuning on QA pairs actually teaches is a mapping from question shape to answer shape: the format, the register, the citation habit, the refusal calibration. It teaches the model how to sound like it read the contract. It does not durably install what the contract says.

Parametric memory is lossy and it is confident about being lossy. The model will happily generate a clause number and a dollar figure that look exactly right and are entirely invented. Fine-tuning made the fabrications more fluent and more legal-sounding, which if anything makes them more dangerous, not less.

So here is the recommendation, stated plainly:

Do not fine-tune a model to memorize facts. If your task needs the model to be correct about the specific contents of specific documents, the fact store belongs in retrieval, not in the weights. Fine-tune to shape behavior, voice, and calibration. Use RAG to supply the facts at inference time. The Part 2 numbers make the case on their own: retrieval cut hallucination by roughly 70 points on exactly the same model.

Fine-tuning and retrieval are not competing options. They solve different problems, and in a serious system you want both.

## Part 4: Putting the Model Inside an Agentic SaaS

Answering a prompt is the easy version of the job. The hard version is behaving like an agent inside a product: reading a live document through tools, deciding when to call which tool, and producing structured edits rather than prose. This is where we spent most of our engineering time, and where the model's personality really showed.

First, the serving shape. Our product speaks the Anthropic Messages API, so we put a thin gateway in front of vLLM. The gateway injects the system prompt, exposes the document tools, and translates between the Anthropic request and response shapes (tool_use blocks, tool_result turns, thinking) and the OpenAI-style API vLLM speaks natively. From the product's point of view it is just another Messages endpoint.

The agentic loop looks like this:

<img width="924" height="540" alt="07-agentic-loop" src="https://github.com/user-attachments/assets/8e8d16e3-734c-47cc-8b78-0138b2be31e1" />


Then we benchmarked it, both for performance and for capability. Performance was the easy part: the serving stack was clean, zero failed requests across the runs, and throughput scaled roughly 9.7x as we increased concurrency. No drama there.

Capability was more interesting, because the model turned out to be strongly bimodal.

What it does well:

- Tool restraint. On questions that should not trigger any tool (off-topic requests, general questions), it essentially never fired a tool spuriously. Its refusal-heavy training pays off again here.
- Explicit, id-anchored calls. When the instruction named a specific paragraph and asked something concrete about it, the model reliably called the right tool with valid, grounded arguments.

What it does poorly:

- Tool initiative. When it thought it already knew the answer, it answered from memory instead of calling the read tool. On definition-lookup style questions it often skipped the tool entirely and confabulated, which is the exact closed-book hallucination from Part 3 wearing a different hat.
- Follow-through on edits. It would correctly read a paragraph before editing it, but then frequently stopped at describing the change in prose instead of emitting the structured edit the product needs.

Sit with that for a second, because it ties the whole post together. The low tool initiative and the closed-book hallucination are not two problems. They are one problem. A model trained to answer from parametric memory will, given the chance, answer from parametric memory, whether that means fabricating a clause or skipping the tool that would have grounded it.

The engineering challenges that fall out of this are concrete:

- Getting a memory-happy model to actually ground on tool output rather than its own priors.
- Forcing tool use for read-style intents, so the model physically cannot answer before it reads. The Anthropic tool_choice control is your friend here.
- Validating grounding after the fact: any identifier the model cites should have come from a real tool result this turn, not from thin air. We reject citations that did not.
- Enforcing read-before-write so no edit is proposed against a paragraph the model has not actually read.
- Translating cleanly between the Anthropic and OpenAI request and response shapes without losing tool or thinking blocks.

And the fix for the capability gap is not a bigger model. It is better data: training on tool-use trajectories where the model calls a tool, receives a real result, and answers from that result, with grounded refusals when the result does not contain the answer. Same lesson as Part 3, one more time. Behavior comes from the data you train on.


## Part 5: This Is Still a Lot of Hands-On Work

Step back and count what it took to get here: quantized loading and LoRA config, chat-template formatting and response-only masking, a leakage-safe grouped split, merging and serving, an evaluation harness with an LLM judge run in both closed-book and retrieval settings, and an agentic gateway with tool translation, forced tool choice, and grounding validation on top. None of it is exotic, but all of it is fiddly and brittle on a single node. Each stage is a place the run can die — a flash-attn build that won't compile, a tokenizer marker mismatch that silently corrupts your masking, an OOM at the merge step where the base model loads into VRAM a second time. A failed long run at hour three isn't rare here; it's the default failure mode, and the GPU meter keeps running the whole time you debug it. As [this comparison of Nebius AI Cloud versus Nebius Token Factory](https://dev.to/shivaylamba/fine-tuning-llms-for-legal-tech-nebius-ai-cloud-vs-nebius-token-factory-a-developers-honest-p61) lays out, raw cloud is infrastructure — dedicated GPUs, full control, and every ounce of operational overhead that implies, billing even while it sits idle at 3am.

If you want the outcome without owning every moving part, [Nebius Token Factory's post-training service](https://nebius.com/services/token-factory/post-training) collapses the seven-stage self-managed pipeline into roughly four steps — sanitize, upload, train, deploy — over an OpenAI-compatible SDK. It fine-tunes across a distributed multi-node backend that scales without code changes, supports long-context and structure-aware decoding so outputs follow your schema, adds distillation to compress the result, and deploys to a serverless per-token endpoint in one step — so no merge, no vLLM, and no idle-GPU bill. You keep the decisions that shape quality (rank, alpha, dropout, learning rate, epochs) and give up only the machinery you didn't want to babysit; the tradeoff is a fixed model catalog, which matters only if you need an exotic checkpoint or run sustained near-capacity inference. The single thesis to take away: fine-tuning shapes behavior, retrieval supplies facts, and tooling turns the result into an agent — keep those three roles clear, and the rest is engineering you can either own end to end or hand to a platform.

