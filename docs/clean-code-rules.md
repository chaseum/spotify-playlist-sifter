# Clean Code Developer Rules

Use this file as a repository-level clean-code reference for `AGENTS.md`, `CLAUDE.md`, Codex skills, Claude skills, and code-review checklists. The rules below are written as enforceable guidance rather than transcript notes.

## How to Apply These Rules

These rules are generic clean-code review guidance. Repository-specific instructions in `AGENTS.md`, `CLAUDE.md`, architecture docs, task prompts, and team conventions override this file.

Do not apply these rules mechanically. A rule should reduce real complexity, improve readability, preserve behavior, or make maintenance safer. Do not introduce abstraction, polymorphism, wrappers, extra files, or indirection just to satisfy a rule.

When a rule conflicts with repo constraints, prefer the repo constraints and explain the tradeoff.

When Claude, Codex, or another coding agent uses this file for refactoring:

- Read repository instructions first.
- Audit only the task-relevant files unless asked for a broad audit.
- Identify the specific smell before changing code.
- Prefer minimal diffs over rewrites.
- Preserve behavior unless the task explicitly requests behavior changes.
- Do not add frameworks, services, libraries, wrappers, interfaces, factories, or generic layers unless they remove real complexity.
- Report what rule each change is meant to satisfy.
- Verify with existing project commands only.

## Core Standard

Code should be readable without requiring the next developer to reverse-engineer intent. Prefer names, functions, structure, and boundaries that make behavior obvious at the call site. When code forces guessing, tracing, mental decoding, or reading unrelated implementation details, treat that as a readability failure.

The goal is not “pretty” code. The goal is code that is easier to read, safer to modify, and harder to misunderstand.

---

# 1. Meaningful Names

## 1.1 Use intention-revealing names

- Name variables, functions, classes, files, and parameters so the reader can tell:
  - why the thing exists,
  - what it represents or does,
  - and how it is meant to be used.
- Do not rely on comments to explain names that should have been clear in the code.
- Avoid single-letter names for domain concepts. A name like `d` forces the reader to guess whether it means days, data, distance, discount, delta, or something else.
- Use domain terms directly when they are known.
- A name is written once but read many times. Optimize for repeated reading, not fast typing.
- Replace puzzle-like calculations with names that expose the formula. For example, prefer names that reveal a pricing formula such as `price`, `tax`, `quantity`, `discount`, or `subtotal` instead of letters like `p`, `t`, or `q`.
- If a developer must trace through surrounding code to understand a variable, the name is not doing its job.

## 1.2 Avoid disinformation in names

- A name must not promise a type, behavior, structure, or contract that the code does not provide.
- Do not call something a `list` unless it behaves like a list. If it is a map/dictionary, name it as a map/dictionary.
- Do not call something a queue, stream, cache, result, handler, provider, client, factory, or service unless that word accurately describes the behavior.
- Avoid names that are visually or semantically easy to confuse.
- Do not create classes, functions, or variables whose names differ only in tiny ways. Autocomplete will make wrong choices likely.
- Avoid characters that look alike in common fonts:
  - lowercase `l` vs. `1`,
  - uppercase `O` vs. `0`.
- If a name can make the code appear to say something different from what it actually does, rename it.
- A name should not make readers trust an assumption that the implementation violates.

## 1.3 Make meaningful distinctions

- If two things have different names, their names must communicate a real difference in purpose or behavior.
- Do not distinguish names with meaningless suffixes, sequence numbers, or filler words.
- Avoid vague class suffixes such as `Manager`, `Handler`, `Processor`, `Helper`, or `Utility` when they hide responsibility instead of clarifying it.
- Prefer role-based names that state the actual responsibility.
- Parameters must be named by their role, not by their position.
- Numbered or generic parameters make different inputs look interchangeable even when they are not.
- If a developer must open multiple implementations to choose the right function, the names are not meaningfully distinct.
- Similar concepts need names that reveal how they differ.
- Different concepts should not be given names that imply they are interchangeable.

## 1.4 Use pronounceable names

- If a name cannot be spoken naturally in a code review, rename it.
- Avoid compressed, vowel-stripped, or cryptic abbreviations that block team discussion.
- Names should be memorable enough that teammates can discuss them without spelling them out character by character.
- Treat code as a social artifact: people need to read it, discuss it, review it, and onboard through it.
- Unpronounceable names create onboarding friction because new developers must decode variables instead of learning the system.

## 1.5 Use searchable names

- Names should be easy to locate across the codebase.
- Numeric constants and single-letter variables are hard to search because they appear everywhere with unrelated meanings.
- Replace magic numbers with named constants when the value carries a rule or domain idea, such as `WorkDaysPerWeek`, `MaxClassesPerStudent`, or `DefaultRetryDelay`.
- Match name length to scope size:
  - very short names may be acceptable only for tiny local scopes,
  - anything used across a method, class, module, or project needs a searchable name.
- Prefer slightly longer names when they make future navigation easier.
- Do not use a raw number or one-letter variable when future maintainers will need to find every use of that rule.

## 1.6 Avoid encodings

- Do not encode type information into names when the language, compiler, and IDE already provide that information.
- Avoid Hungarian notation and similar prefixes/suffixes that duplicate type information.
- Let names describe intent, not implementation type.
- If the type changes, a type-encoded name becomes a maintenance liability.
- Encoding solved a tooling problem that modern IDEs and compilers already solve.

## 1.7 Avoid mental mapping

- Do not force readers to maintain a private translation table for abbreviations.
- A reader should not need to remember that `u` means URL, `usr` means user, `perm` means permissions, or `adm` means admin status.
- Use domain words directly.
- If a loop validates transactions, name the collection and item accordingly.
- If a calculation is price plus tax times quantity, make those concepts visible in the parameter and variable names.
- Clarity is more important than clever compression.
- Code should tell the reader what it does instead of making the reader decode what every abbreviation means.

---

# 2. Function Design

## 2.1 Keep functions small

- Long functions bury intent under implementation noise.
- Make functions small enough that the reader understands the main flow without needing a verbal explanation.
- Extract low-level details behind clearly named functions.
- Move heavy loops or complex branches into functions whose names explain their purpose.
- Blocks inside `if`, `else`, `while`, and similar structures should usually stay short. A common target is one line: a call to a well-named function.
- Small functions create named steps, which lets the reader understand what happens without being forced into how it happens.
- A function should tell a story at the correct level of detail.

## 2.2 Make each function do one thing

- A function that does multiple things has:
  - multiple reasons to change,
  - multiple reasons to break,
  - multiple kinds of tests,
  - and multiple ways to confuse readers.
- A function that does one thing has one purpose and becomes a reusable building block.
- Use two tests to detect multi-responsibility functions:
  - If the function can be divided into separately labeled sections, it is doing more than one thing.
  - If you can extract another function with a meaningful name that is not just a restatement of the implementation, the original function is doing more than one thing.
- Stop extracting when the only possible extracted name merely repeats the existing function’s purpose.
- A function that decides and delegates can still be doing one thing if the delegated details are separate concepts.

## 2.3 Keep one level of abstraction per function

- A function should read like a top-down narrative.
- High-level functions should coordinate intent, not contain low-level API syntax.
- Mid-level functions should break broad goals into smaller concepts.
- Low-level functions should perform concrete execution details.
- Do not let a high-level operation know raw details of a third-party API unless that is the function’s actual responsibility.
- Each function should describe its scope and point to the next level down.
- Example pattern:
  - To process an order, validate stock, calculate the bill, charge the customer, and notify the warehouse.
  - To calculate the bill, sum items, apply discounts, and add tax.
- Keep abstraction layers separated so readers can dive deeper only when they need the details.
- Do not mix orchestration, validation, low-level infrastructure calls, formatting, and error translation in one method unless the method’s responsibility is truly that combined operation.

## 2.4 Prefer polymorphism over repeated switch logic

- Switch statements often do multiple things by nature.
- If the same switch appears in pay calculation, benefits, scheduling, reporting, and other logic, the design is brittle.
- Adding a new type should not require hunting for every switch in the codebase.
- Prefer a design where each type owns its behavior.
- If a switch is unavoidable, isolate it in a factory or mapper whose only job is object creation or translation.
- After creation, dispatch should happen through polymorphism or a clearly owned strategy rather than repeated switch statements.
- Each object should know how to perform its own behavior.
- Do not create polymorphism just to avoid one simple switch. Repeated switch logic is the smell, not every switch expression.

## 2.5 Treat clean code as rewriting

- Do not expect the first draft to be clean.
- First drafts often contain nested loops, unclear names, long argument lists, and duplication.
- Refactor iteratively:
  - split functions,
  - rename concepts,
  - remove duplication,
  - lower argument counts,
  - and align abstraction levels.
- Refactor with test coverage or equivalent behavior checks when behavior must be protected.
- Clean code is rewritten into shape.
- Do not rewrite working code just for style. Refactor because the current shape creates real maintenance risk.

---

# 3. Function Arguments

## 3.1 Minimize argument count

- Zero arguments is ideal when the function already owns the needed state.
- One argument is usually clear.
- Two arguments are acceptable when the relationship is obvious.
- Three arguments should trigger suspicion and usually signal that related data wants to become an object.
- Five or more arguments create chaos: call order matters, test combinations explode, and developers repeatedly check documentation.
- When arguments pile up, group related values into a named object and pass the concept instead of the pieces.
- Reducing argument count should make the call site clearer, not hide unrelated values inside a vague bag of options.

## 3.2 Avoid flag arguments

- A boolean is acceptable when it is actual data, such as setting visible state to `true`.
- A boolean is a problem when it selects which code path the function runs.
- Flag arguments usually mean one function is doing two jobs.
- Replace flag-based functions with separate functions whose names communicate the distinct behaviors.
- A call site with `true` or `false` should not require opening the implementation to understand what happens.
- If a boolean chooses between two operations, name the two operations directly.

## 3.3 Avoid output arguments

- Arguments should normally carry data into a function.
- Return values should carry data out.
- Output arguments violate that expectation by modifying inputs instead of returning results.
- Prefer returning the result directly or returning a named result object.
- A caller should not need to inspect which input object was mutated to understand the result.

## 3.4 Use single-argument functions for clear patterns

A one-argument function should usually fit one of these patterns:

- **Question:** pass something in and get an answer back.
- **Transformation:** pass an input in and receive a new value out.
- **Event handling:** pass an event or fact that occurred so the system can react.

If the argument does not fit one of these patterns, inspect whether the function is hiding side effects, mixed responsibilities, or unclear ownership.

## 3.5 Make argument relationships obvious

- Two arguments are fine when they are two halves of one idea, such as coordinates.
- Do not pass unrelated concepts as peers when one concept clearly owns or contains the other.
- If order is easy to mix up, restructure the API or make one argument the owner.
- Avoid triads where possible.
- If three arguments are unavoidable, they need a rigid, natural order that readers already expect.
- Use function names to clarify the noun being acted on.
- Let the function name be the action and the argument be the thing acted upon.
- Encode order into the name when it improves readability, such as top-right and bottom-left bounds.
- The argument list should guide readers, not make them stop and check documentation.

---

# 4. Side Effects, Commands, Queries, and Duplication

## 4.1 Avoid hidden side effects

- A function must not do more than its name promises.
- A function named like a check should not also start a session, reset state, empty a cart, modify preferences, set class properties, or mutate global state.
- Hidden side effects make functions lie.
- Renaming a side-effecting function can make the name honest, but if the function still does two things, the design is still wrong.
- Prefer moving the side effect out so one function performs the check and another performs the state change.
- A call site should make state changes obvious.

## 4.2 Separate commands from queries

- Commands change state.
- Queries return answers.
- Do not mix command behavior and query behavior in one function.
- A function that sets an attribute and also reports whether it previously existed is doing two jobs.
- Split mixed functions into one query and one command.
- The resulting flow should read naturally: ask whether something exists, then perform the action if needed.
- Calling a function just to check something should never accidentally change data.
- A method’s name should make it obvious whether it is asking a question or performing an action.

## 4.3 Eliminate duplication

- Every piece of knowledge should have one unambiguous, authoritative representation in the system.
- Do not repeat the same fetch, timeout, validation, mapping, formatting, protocol, or error-checking logic across many functions.
- Repeated logic creates missed-update bugs when only some copies are changed.
- Extract duplicated knowledge into one function, component, class, constant, or abstraction.
- Make changes in one place whenever the underlying rule changes.
- Do not extract merely similar-looking code if the repeated pieces do not represent the same knowledge.
- “One truth, one place” applies to rules and decisions, not accidental shape.

---

# 5. Comments and Documentation

## 5.1 Assume comments can lie

- Code changes, moves, splits, and merges.
- Comments often stay behind and keep telling the old story.
- An inaccurate comment is worse than no comment because it actively deceives the reader.
- Do not use comments as a substitute for clear names, clean functions, or good structure.
- Use comments only when the code cannot express the needed information by itself.
- If you write a comment, maintain it with the same seriousness as code.

## 5.2 Use comments to explain context the code cannot show

Good comments are valid when they communicate information outside the code’s syntax:

- A business rule that prevents a future developer from “optimizing away” an intentional limit.
- A plain-English translation of a dense pattern or non-obvious expression.
- A clarification of non-intuitive comparison, ordering, or math behavior.
- A warning that a test is slow and should be skipped during quick cycles.
- A warning that a tempting optimization causes concurrency bugs.
- An amplification note showing that a small-looking detail matters more than it appears.
- A reasoned TODO for work that cannot happen yet because of an external blocker.
- A warning that a workaround exists because of a known browser, library, runtime, or infrastructure issue.

## 5.3 Write TODOs with constraints, not excuses

- A TODO is valid when the work should be done but cannot be done yet.
- The TODO must explain the actual constraint.
- Do not use TODOs to delay cleanup without a reason.
- Avoid vague TODOs like “fix later” or “not sure.”
- A useful TODO tells the next developer:
  - what is wrong,
  - why it remains,
  - what condition should allow removal,
  - and where to look if there is a known external dependency.

## 5.4 Document public APIs for external users

- Internal code should usually be understandable from the implementation.
- Public libraries and APIs need documentation because external users should not have to read the implementation to use them correctly.
- Good public documentation should include:
  - what the API does,
  - what inputs it accepts,
  - what it returns,
  - what can go wrong,
  - and a usage example.
- When copyright or license headers are required, refer to a standard license rather than writing a custom legal block.
- Keep legal headers at the top of the file where IDEs can collapse them.

## 5.5 Remove redundant and noisy comments

- Do not write comments that merely restate the code.
- Comments like “if cart is empty, return early” add words without adding understanding.
- Avoid comments that exist only because a team rule requires every function to have documentation.
- Redundant comments create clutter, increase maintenance work, and train developers to ignore comments.
- When comments say nothing new, important comments become easier to miss.
- Respect the reader’s time: interrupt with a comment only when the code cannot say it.

## 5.6 Avoid misleading, ambiguous, and non-local comments

- A technically true comment can still mislead if it only describes part of the behavior.
- Do not write comments that give the reader false confidence to stop reading.
- Do not write comments that raise more questions than they answer.
- If a comment says “allow room for header and padding,” it must make clear which code handles the header, which handles the padding, and why.
- Do not comment on behavior controlled somewhere else. If the default value lives in another file, do not describe that default locally.
- Keep comments about the code immediately next to them.
- A good comment is specific, obvious, and local.
- If a comment forces the reader to guess or go hunting, it is hurting readability.

## 5.7 Delete commented-out code and historical clutter

- Do not keep dead code in comments.
- Version control already stores removed code.
- Do not keep author attributions in files as ownership markers; files change over time and the attribution becomes stale.
- Do not keep journal comments or dated edit logs in code; version control handles history better.
- Code files should contain what runs today, not museum artifacts.
- If code is not used, delete it. If it is needed later, recover it from version control.

## 5.8 Do not use comments to apologize for poor structure

- Closing-brace comments are a symptom of functions that are too long or too deeply nested.
- Position markers are often a symptom of a file doing too many unrelated things.
- Separators can make a mess look organized without reducing complexity.
- Rare position markers may be acceptable for framework-required boilerplate that naturally splits into groups, but overuse turns into noise.
- If a comment is compensating for poor structure, fix the structure.
- Do not use comments to make a large, mixed-responsibility file look organized.

## 5.9 Keep comments clear, relevant, and readable in the editor

- Do not write vague comments with unknown names, unclear edge cases, or uncertainty without an actionable next step.
- If you are unsure, write a clear TODO that describes the real constraint.
- Do not write a novel for a one-line function.
- Delete historical details that do not help current maintenance.
- Avoid HTML-heavy comments that look good in generated docs but are hard to read and edit in source.
- Prefer plain text that is readable where developers actually work.
- A good comment should be clear, relevant, and readable before it is rendered by external documentation tooling.

---

# 6. Formatting and File Organization

## 6.1 Make source files read like a newspaper

- Put the highest-level function near the top so the reader gets the headline first.
- The top-level function should communicate the major steps of the file or module.
- Place supporting functions below the functions that call them when it improves natural reading flow.
- Let the file descend from high-level concepts to lower-level details.
- When a reader sees a function call, they should usually find its definition close below.
- Group functions by conceptual affinity when they serve a similar purpose, such as formatting utilities.
- Use a structure like:
  - big picture at the top,
  - supporting functions downward in call order,
  - shared utilities grouped by purpose.
- Do not make readers jump around a file to understand the normal flow.

## 6.2 Use vertical spacing to reveal concepts

- Blank lines should separate concepts.
- Related lines should stay vertically dense.
- Do not turn code into a wall of text.
- Do not scatter blank lines between tightly related operations.
- Use spacing to help the reader scan groups:
  - data extraction,
  - business logic,
  - result construction.
- Good spacing lets the reader scan the structure before reading every line.
- Too much spacing disconnects related code; too little spacing makes everything look the same.

## 6.3 Use indentation as visual hierarchy

- Each scope level should have its own indentation.
- Indentation should make nesting visible at a glance.
- Formatting should help the code speak before it is read.
- Deep indentation is often a smell: it may indicate nested conditionals, mixed error handling, or too much logic in one function.
- Do not fight the team formatter. Consistent indentation matters more than personal style.

## 6.4 Declare variables close to use

- Do not declare local variables early if they are not used until much later.
- Every early declaration becomes mental baggage the reader must carry.
- Move locals into the smallest scope where they are needed.
- Encounter variables only when they become relevant.
- Do not keep a variable at the top of a function merely out of habit.

## 6.5 Keep class properties in a designated place

- Class properties are shared by design.
- Do not place a shared property near one method just because that method uses it.
- Keep fields/properties in the team’s chosen standard location, often near the top of the class.
- Team consistency matters more than personal formatting preference.
- Locality rules for local variables do not automatically apply to class-level fields/properties.

## 6.6 Follow team formatting standards

- Braces, tabs vs. spaces, quotes, property placement, and similar formatting rules should be team decisions.
- Consistent formatting prevents style from getting in the way of understanding.
- Do not make readers mentally re-parse formatting conventions file by file.
- Prefer the repository formatter/linter over personal taste.
- Avoid churn-only formatting diffs unless the task is explicitly formatting cleanup.

---

# 7. Objects, Data Structures, and Boundaries

## 7.1 Do not blindly add getters and setters

- Making fields private and then adding getters and setters for every field effectively exposes the data anyway.
- The reason to keep variables private is to preserve freedom to change storage without breaking callers.
- Exposing the shape of the data removes that freedom.
- Hiding implementation is not the same as putting functions in front of fields.
- Real abstraction exposes behavior or meaningful operations, not raw structure.
- Do not create fake encapsulation that leaks the same data shape through methods.

## 7.2 Expose behavior, not storage

- Two classes can represent the same concept with different internal forms, such as rectangular coordinates vs. polar coordinates.
- Callers should not need to know how the data is stored.
- A useful interface can enforce an access policy, such as reading coordinates independently but setting coordinate pairs atomically.
- Public fields cannot enforce those policies.
- Prefer operations that describe what users can do with the data rather than how the data is stored.
- For example, a vehicle interface should expose behavior like percentage of fuel remaining rather than leaking whether storage uses gallons, liters, diesel, electric charge, or some other representation.
- Do not expose storage details unless the type is intentionally a data structure.

## 7.3 Choose procedural data structures or objects based on expected change

- Every class design is a bet on what kind of change will come next.
- Procedural code with data structures makes it easy to add new operations because existing data types do not change.
- Procedural code makes it harder to add new data types because every operation must learn the new case.
- Object-oriented code makes it easy to add new types because each type owns its behavior.
- Object-oriented code makes it harder to add new operations because every type needs the new method.
- Do not assume everything should be an object.
- Choose data structures plus procedures when you expect more new operations.
- Choose objects when you expect more new types.
- Be explicit about which kind of change the design is optimizing for.

## 7.4 Follow the Law of Demeter for objects

- Talk to friends, not strangers.
- A method should call methods only on:
  - itself,
  - objects it creates,
  - objects passed as arguments,
  - and objects it holds as fields.
- Do not chain through objects returned by previous calls when those objects are real behavior-hiding objects.
- A chain like `context.Options.ScratchDirectory.AbsolutePath` gives one line too much structural knowledge.
- Whether a chain is a Law of Demeter problem depends on whether the targets are objects or data structures.
- Data structures expose internals by design; the Law of Demeter does not apply the same way.
- Getters on data structures create ambiguity by making raw data access look like object collaboration.
- If the caller needs a scratch file, tell the owning object to create or provide the scratch file instead of pulling apart its internal structure.
- Do not fix a chain by collapsing every intermediate object into a giant method name; that only moves structural knowledge into the name.
- Fix the design by asking which object should own the operation.

## 7.5 Avoid object/data hybrids

- A class that exposes data through getters/setters and also contains business behavior is usually a hybrid.
- Hybrids are the worst of both worlds:
  - leaked data makes it hard to add new behavior safely,
  - embedded behavior makes it hard to add new types cleanly.
- Pure data structures expose data and do not contain business behavior.
- DTOs should carry data between boundaries and do nothing else.
- Active records may include navigational persistence methods like `save` and `delete` because they map to database rows.
- Do not add business rules to active records.
- Move business logic into separate objects when needed.
- Commit to one identity:
  - objects hide data and expose behavior,
  - data structures expose data and contain little or no behavior.
- Do not build half-object, half-data types unless a framework boundary requires it and the tradeoff is explicit.

---

# 8. Error Handling

## 8.1 Separate algorithms from error handling

- Error handling should not bury the main algorithm.
- Return-code style error handling often forces two concerns into one structure:
  - what happens when the operation works,
  - and what happens when each step fails.
- Deeply nested checks make the real sequence of steps hard to see.
- Prefer code where the normal algorithm reads as a clear list of steps.
- Move error handling to a separate place when it obscures the main flow.
- Exceptions can keep normal processing flat and readable when they represent real failures.
- Extract normal processing and error handling into separate functions when a `try/catch` block makes the function hard to read.
- A reader should be able to understand the main flow without mentally executing every failure branch.

## 8.2 Prefer exceptions to ambiguous error codes for real failures

- Returning error codes leads to nested checks inside the function and at every call site.
- Callers can silently ignore error codes unless every call site handles them immediately.
- Shared error-code enums create coupling across many files; changing the enum can break large parts of the codebase.
- Use exceptions to keep normal processing flat and readable when something actually failed.
- Extract normal processing and error processing into separate functions so they do not sit side by side in one tangled structure.
- Prefer code that reads as a sequence of steps, with failure handling separated.
- Do not return fake success values that hide failed operations.

## 8.3 Do not use exceptions for expected control flow

- Exceptions are for behavior that actually breaks, not for branches the code already expects.
- Do not use `try/catch` as an ordinary conditional.
- If a calculation, lookup, parser, or mapper has two valid outcomes, model both outcomes directly instead of throwing for one of them.
- A missing optional value, default fallback, empty result, or known “not found” path should usually be represented with:
  - a default object,
  - a nullable/optional result,
  - a result type,
  - an explicit boolean check,
  - or a normal branch.
- If the caller expects the fallback path during normal execution, the fallback should be visible in the normal flow.
- Catch blocks should handle failures, not routine business choices.
- Prefer one clear success path with an explicit fallback over a success path plus an exception path that secretly acts like an `else`.
- Example: if regional tax rules are optional and default tax is valid, return a default tax rule instead of throwing and catching an exception to choose the default.

## 8.4 Define exception contracts early when failure behavior is part of the API

- When you know a function can fail in a specific way, define the failure contract before filling in the implementation.
- Write the expected failure behavior first when the failure is important to callers.
- A `try/catch` can act as a contract by translating internal failures into the exception type callers should expect.
- Tests should cover the failure contract when behavior depends on it.
- Anything added inside the protected operation should stay inside the same failure contract unless there is a reason to expose a new failure type.
- Do not let every low-level failure leak through a public function unchanged.

## 8.5 Own your exception types at system boundaries

- Exception types are part of your code’s design.
- If code catches a third-party library’s exception types directly everywhere, the library’s shape has become part of your architecture.
- When multiple library exceptions mean the same thing to your system, translate them into one system-owned exception.
- Use boundary classes/adapters/wrappers to translate library-specific exceptions into application-specific failures when that reduces coupling.
- Do not over-wrap libraries in small projects or simple flows just to satisfy this rule. Repository-specific guidance may prefer direct SDK usage.
- Wrap or translate when:
  - the third-party exception types leak across many files,
  - several library errors are handled the same way,
  - the library may be replaced,
  - or callers need a stable domain-specific failure contract.
- Do not wrap when:
  - one file owns the library call,
  - the exception is handled locally,
  - or the wrapper would only add fake extensibility.
- The goal is to make failure behavior understandable and stable, not to create abstraction for its own sake.

---

# 9. Refactor Checklist for AI Coding Agents

Use this checklist before editing code with these rules.

## 9.1 Before editing

- Read repository instructions first.
- Identify the exact smell:
  - misleading name,
  - oversized function,
  - mixed abstraction level,
  - hidden side effect,
  - excessive argument list,
  - flag argument,
  - duplicated knowledge,
  - stale/noisy comment,
  - object/data hybrid,
  - error handling mixed with normal flow.
- Identify the files that will be touched.
- State the behavior that must remain unchanged.
- Choose the smallest safe change.
- Identify the verification command from existing project tooling.

## 9.2 During editing

- Preserve public behavior unless explicitly asked to change it.
- Keep diffs reviewable.
- Rename for clarity only when the new name communicates real intent.
- Extract functions only when the extracted function gets a meaningful name.
- Extract shared code only when it represents the same knowledge.
- Do not create new layers, wrappers, interfaces, factories, or files unless they remove real complexity.
- Keep comments local, accurate, and necessary.
- Delete dead commented-out code.
- Avoid broad formatting churn.

## 9.3 After editing

- Run the most relevant existing check.
- If checks cannot run, report why.
- Summarize:
  - files changed,
  - rules applied,
  - complexity removed,
  - behavior preserved,
  - commands run,
  - pass/fail result,
  - and remaining risks.
- If a clean-code rule was intentionally not applied because of repo constraints, explain the tradeoff.

---

# 10. Quick Review Questions

Before approving a refactor, ask:

1. Did this make the code easier to read at the call site?
2. Did this reduce real complexity, or merely move it?
3. Did every new name reveal intent?
4. Did any function still mix unrelated responsibilities?
5. Did any function operate at multiple abstraction levels?
6. Did any boolean argument secretly choose between two behaviors?
7. Did any argument list want to become a named object?
8. Did any comments restate code instead of adding context?
9. Did any comments describe behavior controlled elsewhere?
10. Did any duplicate rule remain in multiple places?
11. Did error handling hide the main algorithm?
12. Did any expected branch use exceptions as normal control flow?
13. Did any object expose data and also own business behavior in a confusing hybrid?
14. Did any refactor introduce abstraction that the repo does not need?
15. Would a reviewer believe the code was intentionally written by someone who understands the system?
