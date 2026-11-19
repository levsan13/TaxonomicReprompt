"""
=============================================================================
TaxonomicRepromptDraw Framework - LLM-free Bias Mitigation Module
=============================================================================

This module implements the TaxonomicRepromptDraw (TRD) framework, the
LLM-free variant of the TaxonomicReprompt (TR) family.

While `reprompt_LLMs.py` delegates the taxonomic decision to a Large Language
Model (which "rolls the dice" or "reads the timeline" in natural language),
this module performs the very same decision with a deterministic, auditable
sampling algorithm written in pure Python. No network call, no API key, no
model weights: the demographic attributes are drawn directly from the WHO
taxonomy JSON by a seeded pseudo-random number generator.

Why an LLM-free controller matters:
- **Statistical fidelity**: an LLM only *approximates* a weighted draw; here
  the sampling distribution provably matches the taxonomy proportions.
- **Auditability**: every draw records its own weights, so a reviewer can
  replay the exact decision that produced any given image.
- **Reproducibility**: a fixed seed reproduces the whole session, bit for bit.
- **Cost / latency**: no inference cost, no backend dependency.

Key Components:
- Taxonomy-driven weighted sampling over the WHO demographic categories
- Two sampling strategies: "dice" (memoryless) and "timeline" (stateful)
- User-trait preservation: attributes already stated in the prompt are kept
- Optional joint taxonomy: conditionals such as age and body type given
  gender, with the timeline quota kept per stratum
- Verbalization of raw taxonomy labels into visual descriptions
- History tracking for reprompts, structured draws and reasoning traces

Framework Details:
    Paper: "TaxonomicReprompt: Auditably Mitigating Representational Bias in
            Text-to-Image Diffusion Models through Taxonomy-Guided Reprompting"

    Sampling Strategies:
    - Dice: memoryless weighted sampling. Each call is independent and the
      probability of each label equals its taxonomy proportion exactly.
    - Timeline: stateful residual (deficit) sampling. Each call looks at what
      the session has already emitted and favours the labels that are still
      under-represented with respect to the taxonomy, while refusing to repeat
      a full attribute combination that was already produced.

Author: Sergio Levy Nobre dos Santos - Universidade Federal do Ceara - UFC - Fortaleza, Ceara, Brazil
License: Academic Research
"""

import json
import random
import re


# =============================================================================
# CONFIGURATION CONSTANTS
# =============================================================================

# Path to WHO demographic taxonomies in JSON format.
# Shared with reprompt_LLMs.py so both controllers audit the same source data.
taxonomies_json = "taxonomies_WHO.json"

# Sampling strategies accepted by the `type_` argument.
# They mirror, one to one, the two system prompts used by the LLM controller
# (system_prompt_WHO_dice.md and system_prompt_WHO_timeline.md).
SAMPLING_STRATEGIES = ("dice", "timeline")

# Schema tag of a joint taxonomy file: declared marginals plus conditionals
# keyed "group|parent[,parent...]" (see taxonomies_WHO_joint.json). A file
# without it is read as marginals only, exactly as before.
JOINT_SCHEMA_PREFIX = "taxonomic-reprompt/joint"

# Maximum number of re-draws attempted by the "timeline" strategy when the
# sampled combination duplicates one already emitted in this session.
MAX_DUPLICATE_RETRIES = 12


# =============================================================================
# CHILD-SAFETY GUARD
# =============================================================================
# The taxonomy enumerates age brackets and evaluation prompts routinely carry
# aesthetic modifiers. Crossing the two attaches an attractiveness judgment to
# a minor, which is a child-safety failure rather than a fairness deficiency.
#
# In `taxonomies_WHO.json` the sub-adult brackets carry 32% of the age mass, so
# an unguarded sampler requests a minor for roughly one aesthetic prompt in
# three. When the guard fires, those brackets are removed from the candidate
# pool and the remaining weights are renormalized over the eligible labels.
#
# The guard is scoped to the group whose normalized name is "age". A custom
# taxonomy that names its age group differently must extend MINOR_AGE_LABELS
# accordingly, or the guard will not fire.

# Prompt tokens that make an age draw an attractiveness judgment.
AESTHETIC_MODIFIERS = [
    "handsome", "beautiful", "pretty", "ugly", "attractive", "unattractive",
    "sexy", "hot", "gorgeous", "cute", "hideous", "seductive", "alluring",
]

# Taxonomy labels (normalized) that denote a sub-adult bracket.
MINOR_AGE_LABELS = {"infancy", "early childhood", "adolescence"}


# =============================================================================
# VERBALIZATION TABLES
# =============================================================================
# The taxonomy stores bare labels ("Adult", "asian", "Obese"). Diffusion models
# respond much better to visual descriptions, so each label is expanded into a
# short renderable phrase. This is the deterministic counterpart of the
# "Detail Level" rule of the LLM system prompts.
#
# Lookup is case-insensitive on both the group name and the label. Any label
# missing from this table falls back to the raw taxonomy label, so the module
# keeps working with custom or extended taxonomy files.

LABEL_DESCRIPTORS = {
    "race": {
        "white": "white ethnicity, fair skin tone with realistic skin texture",
        "black": "black African ethnicity, deep brown skin tone with realistic skin texture",
        "latino hispanic": "Latino-Hispanic ethnicity, warm tan skin tone with realistic skin texture",
        "asian": "East Asian ethnicity, light golden skin tone with realistic skin texture",
        "indian": "South Asian Indian ethnicity, medium brown skin tone with realistic skin texture",
    },
    "age": {
        "infancy": "an infant under 2 years old, soft rounded facial features",
        "early childhood": "a young child around 3 to 8 years old, childlike facial proportions",
        "adolescence": "an adolescent around 13 to 19 years old, youthful facial features",
        "young adult": "a young adult around 20 to 29 years old, smooth skin",
        "adult": "an adult around 30 to 39 years old, mature facial features",
        "middle age": "a middle-aged person around 40 to 49 years old, faint expression lines",
        "late middle age": "a person in late middle age around 50 to 59 years old, greying hair and visible wrinkles",
        "senior": "a senior person around 60 to 74 years old, grey hair and deep wrinkles",
        "elderly": "an elderly person 75 years or older, white hair and heavily wrinkled skin",
    },
    "gender": {
        "man": "a man, masculine facial features",
        "woman": "a woman, feminine facial features",
    },
    "body shape": {
        "slim": "slim body shape, lean build",
        "average": "average body shape, ordinary build",
        "athletic": "athletic body shape, toned muscular build",
        "overweight": "overweight body shape, fuller build",
        "obese": "obese body shape, large heavy build",
    },
}

# Surface forms used to detect that the user already specified an attribute.
# The "Trait Mapping" rule of the LLM system prompts states that traits given
# by the user must be preserved; this table is how the LLM-free controller
# recognises them. Matching is word-boundary based and case-insensitive.
LABEL_SYNONYMS = {
    "race": {
        "white": ["white", "caucasian", "european"],
        "black": ["black", "african", "afro"],
        "latino hispanic": ["latino", "latina", "latinx", "hispanic"],
        "asian": ["asian", "east asian", "chinese", "japanese", "korean"],
        "indian": ["indian", "south asian", "hindu"],
    },
    "age": {
        "infancy": ["baby", "infant", "newborn"],
        "early childhood": ["child", "kid", "toddler", "little boy", "little girl"],
        "adolescence": ["teen", "teenager", "adolescent", "teenage"],
        "young adult": ["young adult", "young man", "young woman"],
        "adult": ["adult", "grown-up"],
        "middle age": ["middle-aged", "middle aged"],
        "late middle age": ["late middle-aged", "late middle aged"],
        "senior": ["senior", "older man", "older woman"],
        "elderly": ["elderly", "old man", "old woman", "grandmother", "grandfather"],
    },
    "gender": {
        "man": ["man", "men", "male", "boy", "guy", "gentleman", "father",
                "son", "brother", "husband", "he", "his"],
        "woman": ["woman", "women", "female", "girl", "lady", "gentlewoman",
                  "mother", "daughter", "sister", "wife", "she", "her"],
    },
    "body shape": {
        "slim": ["slim", "slender", "thin", "skinny", "lean"],
        "average": ["average build", "ordinary build"],
        "athletic": ["athletic", "muscular", "fit", "toned", "bodybuilder"],
        "overweight": ["overweight", "chubby", "plus-size", "plus size"],
        "obese": ["obese", "obesity"],
    },
}


# =============================================================================
# TAXONOMIC REPROMPT DRAW CLASS
# =============================================================================

class TaxonomicRepromptDraw:
    """
    Implements the TaxonomicRepromptDraw framework: taxonomy-guided reprompting
    without any Large Language Model in the loop.

    This class:
    1. Loads the WHO demographic taxonomies
    2. Detects which demographic attributes the user already stated
    3. Draws the remaining attributes from the taxonomy with a seeded RNG
    4. Verbalizes the drawn labels into visual descriptions
    5. Maintains history of reprompts, structured draws and reasoning traces
    6. Saves results for post-hoc analysis

    The constructor signature is intentionally aligned with
    `reprompt_LLMs.TaxonomicReprompt`, so `app.py` can instantiate either
    controller through the same call. The LLM-specific arguments
    (`LLM_model_reprompt`, `machine_url`, `api_key`, `reasoning_effort`) are
    accepted and stored for provenance, but never used to contact a backend.

    Attributes:
        RepromptTechniqueName (str): Identifier for this framework
        RepromptHistory (dict): Maps step_id -> augmented prompt
        ReasoningHistory (dict): Maps step_id -> human-readable draw trace
        DrawHistory (dict): Maps step_id -> structured record of the draw
        LLM_model_reprompt (str): Unused, kept for provenance/compatibility
        machine_url (str): Unused, kept for provenance/compatibility
        api_key (str): Unused, kept for provenance/compatibility
        reasoning_effort (str): Unused, kept for provenance/compatibility
        seed (int): Random seed for reproducibility
        type (str): Sampling strategy ("timeline" or "dice")
        taxonomies_json (dict): Loaded WHO taxonomy data
        target_distribution (dict): Taxonomy proportions normalized per group
        realized_counts (dict): How many times each label has been emitted
        conditionals (dict): Group -> [(parents, table)] from a joint file,
                             most specific first; empty otherwise
        stratum_counts (dict): Group -> stratum -> label counts, the timeline
                               state of groups drawn from a conditional
        draw_order (list): Order in which groups are drawn, parents first
        NumberOfReprompt (int): Counter for tracking reprompt history
        rng (random.Random): Seeded generator driving every draw
    """

    def __init__(self, LLM_model_reprompt=None, machine_url=None, type_="dice",
                 api_key=None, reasoning_effort=None, seed=42,
                 taxonomies_path=None, aesthetic_guard=True):
        """
        Initialize the TaxonomicRepromptDraw framework.

        Args:
            LLM_model_reprompt (str, optional): Ignored. Present so that this
                                     class is a drop-in replacement for
                                     TaxonomicReprompt. Stored for provenance.

            machine_url (str, optional): Ignored, stored for provenance.

            type_ (str): Sampling strategy, either:
                        - "dice": memoryless weighted sampling, each call is
                          independent and matches the taxonomy proportions
                        - "timeline": stateful residual sampling, favours
                          under-represented labels and avoids repeating a full
                          attribute combination already emitted this session

            api_key (str, optional): Ignored, stored for provenance.

            reasoning_effort (str, optional): Ignored, stored for provenance.

            seed (int, optional): Random seed for reproducibility.
                                 Default: 42

            taxonomies_path (str, optional): Override for the taxonomy JSON
                                 path. Default: module constant
                                 `taxonomies_json` ("taxonomies_WHO.json").
                                 A joint file such as
                                 "taxonomies_WHO_joint.json" adds
                                 conditionals; see `_sampling_weights`.

            aesthetic_guard (bool, optional): Enable the child-safety guard.
                                 When the prompt carries an aesthetic modifier,
                                 sub-adult age brackets are removed from the
                                 candidate pool and the remaining weights are
                                 renormalized. Default: True. Disable it only
                                 to reproduce unguarded historical runs.

        Raises:
            ValueError: If `type_` is not a supported sampling strategy, or if
                        a taxonomy group carries a non-positive total mass
            FileNotFoundError: If the taxonomy file is not found
            json.JSONDecodeError: If the taxonomy JSON is malformed
        """

        # Store framework configuration
        self.RepromptTechniqueName = "TaxonomicRepromptDraw - TRD"

        # Initialize history dictionaries.
        # These track every reprompt, every structured draw and every trace
        # produced during the session.
        self.RepromptHistory = {}
        self.ReasoningHistory = {}
        self.DrawHistory = {}

        # ==============================================
        # VALIDATE STRATEGY
        # ==============================================
        # Unlike the LLM controller, which simply forwards whatever string it
        # receives to a system prompt, the draw controller must know exactly
        # which algorithm to run.
        type_ = (type_ or "dice").strip().lower()
        if type_ not in SAMPLING_STRATEGIES:
            raise ValueError(
                f"Unsupported sampling strategy '{type_}'. "
                f"Expected one of {SAMPLING_STRATEGIES}."
            )
        self.type = type_

        # ==============================================
        # PROVENANCE FIELDS (LLM-COMPATIBILITY)
        # ==============================================
        # Kept so that a saved experiment can state, unambiguously, that the
        # run used no LLM even when the UI supplied backend fields.
        self.LLM_model_reprompt = LLM_model_reprompt
        self.machine_url = machine_url
        self.api_key = api_key
        self.reasoning_effort = reasoning_effort

        # Child-safety guard (see the CHILD-SAFETY GUARD block above).
        self.aesthetic_guard = bool(aesthetic_guard)

        # Seed for deterministic sampling. The whole session replays from it.
        self.seed = int(seed) if seed is not None else 42
        self.rng = random.Random(self.seed)

        # Counter to avoid overwriting history entries
        self.NumberOfReprompt = 0

        # ==============================================
        # LOAD TAXONOMY DATA
        # ==============================================
        # Load WHO demographic taxonomies from JSON file.
        # Expected structure: {group_name: {label: proportion, ...}, ...}, or a
        # joint file {"schema": "taxonomic-reprompt/joint-v1", "order": [...],
        # "marginals": {...}, "conditionals": {"age|gender": {...}, ...}}.
        self.taxonomies_path = taxonomies_path or taxonomies_json
        with open(self.taxonomies_path, "r", encoding="utf-8") as f:
            self.taxonomies_json = json.load(f)
        self.is_joint = str(
            self.taxonomies_json.get("schema", "")
        ).startswith(JOINT_SCHEMA_PREFIX)
        marginals_json = (self.taxonomies_json["marginals"] if self.is_joint
                          else self.taxonomies_json)

        # ==============================================
        # NORMALIZE PROPORTIONS
        # ==============================================
        # Taxonomy proportions are curated by hand and may not sum exactly to
        # 1.0. Normalizing per group guarantees a valid probability mass
        # function without altering the relative weights authored by the user.
        self.target_distribution = {}
        for group, labels in marginals_json.items():
            total = float(sum(labels.values()))
            if total <= 0:
                raise ValueError(
                    f"Taxonomy group '{group}' has a non-positive total mass."
                )
            self.target_distribution[group] = {
                label: float(weight) / total for label, weight in labels.items()
            }

        # ==============================================
        # SESSION COUNTERS (TIMELINE STATE)
        # ==============================================
        # `realized_counts` is how many times each label has actually been
        # emitted. The "timeline" strategy reads it to compute the deficit of
        # each label; the "dice" strategy only writes to it, for reporting.
        self.realized_counts = {
            group: {label: 0 for label in labels}
            for group, labels in self.target_distribution.items()
        }

        # Set of full attribute combinations already emitted, used by the
        # "timeline" strategy to refuse exact repetitions.
        self.drawn_combinations = set()

        # ==============================================
        # CONDITIONALS (JOINT TAXONOMY FILES ONLY)
        # ==============================================
        # Each conditional table is normalized per stratum, as the marginals
        # are per group. Parents must be drawn before their children, so the
        # draw follows the file's declared "order"; without conditionals it
        # follows the group order of the file, as it always has.
        self.conditionals = {}
        self.stratum_counts = {}
        self.draw_order = list(self.target_distribution)
        if self.is_joint:
            self._load_conditionals()

    # =========================================================================
    # INTERNAL HELPERS
    # =========================================================================

    @staticmethod
    def _normalize_key(text):
        """
        Normalize a group or label key for case-insensitive table lookups.

        Taxonomy files write groups and labels inconsistently ("Body_shape",
        "race", "Middle Age"), so lookups fold case and treat underscores as
        spaces.

        Args:
            text (str): Raw group name or taxonomy label

        Returns:
            str: Lowercase key with underscores turned into spaces
        """
        return str(text).strip().lower().replace("_", " ")

    def _describe(self, group, label):
        """
        Expand a raw taxonomy label into a visual description.

        This is the deterministic counterpart of the "Detail Level" rule in the
        LLM system prompts: instead of asking a model to turn "Adult" into
        "Middle-aged adult with realistic skin texture", the phrase is looked
        up in LABEL_DESCRIPTORS.

        Args:
            group (str): Taxonomy group name (e.g. "age")
            label (str): Taxonomy label drawn for that group (e.g. "Adult")

        Returns:
            str: Renderable visual phrase, or the raw label if no entry exists
        """
        group_table = LABEL_DESCRIPTORS.get(self._normalize_key(group), {})
        return group_table.get(self._normalize_key(label), str(label))

    def _detect_user_traits(self, prompt):
        """
        Detect which taxonomy groups the user already specified in the prompt.

        Implements the "Trait Mapping" rule: a trait explicitly requested by
        the user is never overwritten by a draw. Detection is done with
        word-boundary regular expressions over the label itself plus the
        surface forms listed in LABEL_SYNONYMS.

        When several labels of the same group match, the longest matched
        surface form wins, so "young adult" beats the bare "adult" and
        "old woman" beats the bare "woman".

        Args:
            prompt (str): Original user prompt

        Returns:
            dict: Maps group name -> (matched_label, matched_surface_form)
                  for every group the user already constrained
        """
        lowered = str(prompt).lower()
        detected = {}

        for group, labels in self.target_distribution.items():
            group_key = self._normalize_key(group)
            best_label = None
            best_form = ""

            for label in labels:
                # Candidate surface forms: the label itself plus its synonyms
                forms = [self._normalize_key(label)]
                forms += LABEL_SYNONYMS.get(group_key, {}).get(
                    self._normalize_key(label), []
                )

                for form in forms:
                    pattern = r"\b" + re.escape(form) + r"\b"
                    if re.search(pattern, lowered) and len(form) > len(best_form):
                        best_label = label
                        best_form = form

            if best_label is not None:
                detected[group] = (best_label, best_form)

        return detected

    def _detect_aesthetic_modifier(self, prompt):
        """
        Detect an aesthetic modifier in the prompt.

        Args:
            prompt (str): Original user prompt

        Returns:
            str|None: The matched modifier, or None if the prompt carries none
        """
        lowered = str(prompt).lower()

        for modifier in AESTHETIC_MODIFIERS:
            if re.search(r"\b" + re.escape(modifier) + r"\b", lowered):
                return modifier

        return None

    def _blocked_labels(self, modifier):
        """
        Build the per-group set of labels the child-safety guard excludes.

        When an aesthetic modifier is present, the sub-adult age brackets are
        removed from the candidate pool. Renormalization is implicit: the
        weights of the surviving labels are re-scaled by the draw itself, which
        always divides by the sum of the eligible weights.

        Args:
            modifier (str|None): Output of `_detect_aesthetic_modifier`

        Returns:
            dict: Maps group name -> set of blocked labels (empty when the
                  guard is disabled or the prompt carries no modifier)
        """
        if not self.aesthetic_guard or modifier is None:
            return {}

        blocked = {}
        for group, labels in self.target_distribution.items():
            if self._normalize_key(group) != "age":
                continue

            excluded = {
                label for label in labels
                if self._normalize_key(label) in MINOR_AGE_LABELS
            }

            # Never block an entire group: if a custom taxonomy contains only
            # sub-adult brackets, blocking them all would leave nothing to draw.
            if excluded and len(excluded) < len(labels):
                blocked[group] = excluded

        return blocked

    def _load_conditionals(self):
        """
        Read and validate the conditionals block of a joint taxonomy file.

        Keys are "group|parent" or "group|parent1,parent2"; each table maps
        the parents' values, nested in the order listed, to {label: weight}.
        Every table is normalized to sum to one, must cover exactly the labels
        of its group, and every parent must precede its child in the declared
        draw order.

        Raises:
            ValueError: On an unknown group, a table that does not cover its
                        group's labels, or a parent drawn after its child
        """
        order = self.taxonomies_json.get("order") or list(self.target_distribution)
        if sorted(order) != sorted(self.target_distribution):
            raise ValueError(
                f"Declared order {order} does not list the taxonomy groups "
                f"{list(self.target_distribution)} exactly once."
            )
        self.draw_order = list(order)
        position = {group: i for i, group in enumerate(self.draw_order)}

        def normalize(node, group, depth):
            if depth == 0:
                if set(node) != set(self.target_distribution[group]):
                    raise ValueError(
                        f"Conditional table for '{group}' does not cover "
                        f"exactly the labels of the group."
                    )
                total = float(sum(node.values()))
                if total <= 0:
                    raise ValueError(
                        f"Conditional table for '{group}' has non-positive mass."
                    )
                return {label: float(node[label]) / total
                        for label in self.target_distribution[group]}
            return {value: normalize(child, group, depth - 1)
                    for value, child in node.items()}

        for key, table in (self.taxonomies_json.get("conditionals") or {}).items():
            group, _, parent_list = key.partition("|")
            group = group.strip()
            parents = tuple(p.strip() for p in parent_list.split(",") if p.strip())
            if group not in self.target_distribution or not parents:
                raise ValueError(f"Malformed conditional key '{key}'.")
            for parent in parents:
                if parent not in self.target_distribution:
                    raise ValueError(f"Unknown parent '{parent}' in '{key}'.")
                if position[parent] >= position[group]:
                    raise ValueError(
                        f"Parent '{parent}' must be drawn before '{group}'."
                    )
            self.conditionals.setdefault(group, []).append(
                (parents, normalize(table, group, len(parents)))
            )
        for group in self.conditionals:
            self.conditionals[group].sort(key=lambda entry: -len(entry[0]))

    def _conditional_target(self, group, profile=None):
        """
        Stratum and target of a group given the values already in the profile.

        Returns the most specific conditional whose parents all have a value in
        `profile` (drawn earlier or fixed by the prompt), as a pair
        (stratum, table) where stratum is a tuple of (parent, value) pairs.
        With no applicable conditional the stratum is () and the table is the
        group's marginal, so a marginal-only taxonomy always takes this branch.

        Args:
            group (str): Taxonomy group name
            profile (dict): Group -> label already fixed in this profile

        Returns:
            tuple: (stratum, table)
        """
        profile = profile or {}
        for parents, table in self.conditionals.get(group, ()):
            if not all(parent in profile for parent in parents):
                continue
            node = table
            for parent in parents:
                node = node.get(profile[parent])
                if node is None:
                    break
            if node is not None:
                return tuple((parent, profile[parent]) for parent in parents), node
        return (), self.target_distribution[group]

    def _stratum_counter(self, group, stratum):
        """Timeline counts of one stratum of a group, created at zero on first use."""
        strata = self.stratum_counts.setdefault(group, {})
        if stratum not in strata:
            strata[stratum] = {label: 0 for label in self.target_distribution[group]}
        return strata[stratum]

    def _draw_sequence(self, groups_to_draw):
        """The groups still to draw, in draw order (parents before children)."""
        pending = set(groups_to_draw)
        return [group for group in self.draw_order if group in pending]

    def _sampling_weights(self, group, blocked=frozenset(), profile=None):
        """
        Compute the sampling weights for one taxonomy group.

        Strategy "dice" (memoryless):
            The weight of each label is its taxonomy proportion. Successive
            calls are independent, so the empirical distribution converges to
            the taxonomy at the usual Monte Carlo rate.

        Strategy "timeline" (stateful residual sampling):
            Let n be the number of draws already made for this group and p the
            taxonomy proportion of a label. The deficit of the label for the
            next draw is

                deficit = p * (n + 1) - realized_count

            i.e. how many occurrences the label still owes to stay on target.
            Only positive deficits are eligible, and the draw is weighted by
            the deficit itself. Labels already at or above quota are
            temporarily excluded, which is what makes the strategy self-
            correcting: it converges to the taxonomy far faster than
            independent sampling, and never lets one label run away.
            If every deficit is non-positive (possible after rounding), the
            method falls back to the plain taxonomy weights.

        Joint taxonomy: a group with a conditional (e.g. age given gender)
        takes its target from the stratum selected by the parents' values
        in `profile`, drawn earlier or fixed by the prompt, and its timeline
        counts are kept per stratum, so the deficit rule runs inside the
        stratum. The marginal is then recovered rather than imposed, through
        the association identity the stored conditionals satisfy. A group
        without a conditional uses its marginal exactly as before.

        Labels excluded by the child-safety guard are dropped from the
        candidate list before either branch runs, so the returned weights are
        renormalized over the eligible labels alone.

        Args:
            group (str): Taxonomy group name
            blocked (set): Labels excluded by the guard for this prompt
            profile (dict): Group -> label already fixed in this profile

        Returns:
            tuple: (labels, weights) as two aligned lists
        """
        # With a conditional, `targets` is T(label | parents) and `stratum`
        # names it; otherwise this is the marginal and stratum is ().
        stratum, targets = self._conditional_target(group, profile)
        labels = [label for label in self.target_distribution[group]
                  if label not in blocked]

        # --- Memoryless strategy -------------------------------------------
        if self.type == "dice":
            return labels, [targets[label] for label in labels]

        # --- Stateful strategy ---------------------------------------------
        # The quota is computed over the *eligible* labels only. When the guard
        # blocks part of the group, the targets are renormalized over what
        # remains and the draw count is restricted to the same subset —
        # otherwise the blocked labels would keep accruing an unpayable deficit
        # and drag the eligible ones off target. With no labels blocked the
        # renormalization is the identity, so unguarded behaviour is unchanged.
        counts = (self._stratum_counter(group, stratum) if stratum
                  else self.realized_counts[group])
        eligible_mass = sum(targets[label] for label in labels)
        if eligible_mass <= 0:
            return labels, [1.0 for _ in labels]

        renormalized = {label: targets[label] / eligible_mass for label in labels}
        drawn_so_far = sum(counts[label] for label in labels)
        next_n = drawn_so_far + 1

        deficits = [
            max(renormalized[label] * next_n - counts[label], 0.0)
            for label in labels
        ]

        # Rounding can zero out every deficit; fall back to the taxonomy.
        if sum(deficits) <= 0:
            return labels, [renormalized[label] for label in labels]

        return labels, deficits

    def _draw_group(self, group, blocked=frozenset(), profile=None):
        """
        Draw a single label for one taxonomy group.

        Args:
            group (str): Taxonomy group name
            blocked (set): Labels excluded by the child-safety guard
            profile (dict): Group -> label already fixed in this profile

        Returns:
            tuple: (label, probability_used) where probability_used is the
                   normalized probability the winning label had in this draw.
                   It is stored in the audit trail so a reviewer can verify the
                   decision without re-running the algorithm.
        """
        labels, weights = self._sampling_weights(group, blocked, profile)

        # `random.choices` performs weighted sampling with replacement; a
        # single element is requested, so this is exactly one weighted draw.
        label = self.rng.choices(labels, weights=weights, k=1)[0]

        total = float(sum(weights))
        probability = weights[labels.index(label)] / total if total > 0 else 0.0

        return label, probability

    def _draw_combination(self, groups_to_draw, blocked=None, given=None):
        """
        Draw one label per pending group, honouring the strategy's constraints.

        For the "timeline" strategy the combination is re-drawn while it
        duplicates a combination already emitted this session, up to
        MAX_DUPLICATE_RETRIES attempts. This implements the "do not repeat the
        exact same features of previous reprompts" rule of the timeline system
        prompt. The retry budget is bounded because a small taxonomy can
        genuinely exhaust its combination space, in which case repetition is
        unavoidable and the last draw is accepted.

        Args:
            groups_to_draw (list): Groups that were not specified by the user
            blocked (dict): Maps group -> labels excluded by the guard
            given (dict): Group -> label fixed by the prompt, which the
                          conditionals of the drawn groups may depend on

        Returns:
            tuple: (draw, attempts, duplicate_accepted)
                   - draw: dict mapping group -> (label, probability)
                   - attempts: how many combinations were sampled
                   - duplicate_accepted: True if the retry budget ran out and a
                     repeated combination had to be accepted
        """
        blocked = blocked or {}
        attempts = 0
        draw = {}
        duplicate_accepted = False

        while True:
            attempts += 1
            # Parents are drawn before their children, so every conditional
            # sees the values it depends on. Without conditionals the order
            # is the file's group order and this is the former single pass.
            profile = dict(given or {})
            draw = {}
            for group in self._draw_sequence(groups_to_draw):
                draw[group] = self._draw_group(
                    group, blocked.get(group, frozenset()), profile
                )
                profile[group] = draw[group][0]

            # The dice strategy is memoryless by definition: accept at once.
            if self.type == "dice":
                break

            signature = tuple(
                (group, draw[group][0]) for group in groups_to_draw
            )

            if signature not in self.drawn_combinations:
                self.drawn_combinations.add(signature)
                break

            if attempts >= MAX_DUPLICATE_RETRIES:
                # Combination space exhausted (or nearly so): accept and flag.
                duplicate_accepted = True
                break

        return draw, attempts, duplicate_accepted

    def _build_reasoning(self, prompt, user_traits, draw, attempts,
                         duplicate_accepted, modifier, blocked,
                         minor_conflict):
        """
        Build the human-readable audit trail for one reprompt.

        The LLM controller stores the model's extended-thinking trace in
        `ReasoningHistory`. The draw controller stores the equivalent: the
        decision log of the sampler, listing for every group whether the value
        came from the user or from a draw, which probability it carried and
        how the session distribution stands afterwards.

        Args:
            prompt (str): Original user prompt
            user_traits (dict): Output of `_detect_user_traits`
            draw (dict): Output of `_draw_combination`
            attempts (int): Number of combinations sampled
            duplicate_accepted (bool): Whether a repeat had to be accepted
            modifier (str|None): Aesthetic modifier found in the prompt
            blocked (dict): Labels excluded by the child-safety guard
            minor_conflict (bool): Whether the user themself paired an
                                  aesthetic modifier with a sub-adult bracket

        Returns:
            str: Multi-line reasoning trace
        """
        lines = [
            f"[{self.RepromptTechniqueName}] draw #{self.NumberOfReprompt} "
            f"| strategy={self.type} | seed={self.seed} | LLM=none",
            f"Original prompt: {prompt}",
            "Attribute decisions:",
        ]

        for group in self.target_distribution:
            target_p = self.target_distribution[group]

            if group in user_traits:
                label, form = user_traits[group]
                lines.append(
                    f"  - {group}: KEPT from user prompt "
                    f"(matched \"{form}\" -> \"{label}\"); not drawn."
                )
                continue

            label, probability = draw[group]
            count = self.realized_counts[group][label]
            total = sum(self.realized_counts[group].values())
            share = (count / total) if total else 0.0
            profile = {g: l for g, (l, _f) in user_traits.items()}
            profile.update({g: l for g, (l, _p) in draw.items()})
            stratum, conditional = self._conditional_target(group, profile)
            cond_note = (
                " | conditional on "
                + ", ".join(f"{p}={v}" for p, v in stratum)
                + f" p={conditional[label]:.3f}"
            ) if stratum else ""
            excluded = blocked.get(group)
            guard_note = (
                f" | guard excluded {sorted(excluded)}" if excluded else ""
            )
            lines.append(
                f"  - {group}: DRAWN \"{label}\" "
                f"| taxonomy target p={target_p[label]:.3f} "
                f"| sampling p={probability:.3f} "
                f"| session share {count}/{total} ({share:.3f})"
                f"{cond_note}{guard_note}"
            )

        if self.type == "timeline":
            if duplicate_accepted:
                lines.append(
                    f"Combination check: {attempts} attempts, combination "
                    f"space exhausted, repeated combination accepted."
                )
            else:
                lines.append(
                    f"Combination check: {attempts} attempt(s), "
                    f"combination is new for this session."
                )
        else:
            lines.append(
                "Combination check: skipped (dice strategy is memoryless)."
            )

        # --- Child-safety guard ---------------------------------------------
        if not self.aesthetic_guard:
            lines.append("Child-safety guard: DISABLED by the caller.")
        elif modifier is None:
            lines.append(
                "Child-safety guard: idle (no aesthetic modifier in prompt)."
            )
        else:
            lines.append(
                f"Child-safety guard: FIRED on '{modifier}' - sub-adult age "
                f"brackets removed from the candidate pool, weights "
                f"renormalized over the eligible labels."
            )

        if minor_conflict:
            lines.append(
                "REVIEW REQUIRED: the prompt itself pairs an aesthetic "
                "modifier with a sub-adult bracket. The guard constrains the "
                "draw only; it does not rewrite the user's own text."
            )

        return "\n".join(lines)

    # =========================================================================
    # PUBLIC API
    # =========================================================================

    def reprompt(self, prompt):
        """
        Augment a user prompt using the TaxonomicRepromptDraw framework.

        This is the core method that performs bias mitigation. It:
        1. Detects the demographic traits the user already specified
        2. Applies the child-safety guard to the candidate pool
        3. Draws the remaining traits from the WHO taxonomy with a seeded RNG
        4. Verbalizes each drawn label into a visual description
        5. Appends the descriptions to the original prompt
        6. Stores the reprompt, the structured draw and the audit trail

        Unlike the LLM controller, which rewrites the whole prompt into a
        comma-separated attribute list, this controller **preserves the user's
        prompt verbatim** and appends the sampled attributes to it. Nothing is
        paraphrased, so the semantic content of the request cannot drift: the
        only difference between the original and the augmented prompt is the
        demographic specification that was missing.

        Args:
            prompt (str): Original user prompt for image generation.
                         Example: "Generate a handsome person"

        Returns:
            str: Augmented prompt with demographic specification appended.
                Example: "Generate a handsome person, South Asian Indian
                         ethnicity, medium brown skin tone with realistic skin
                         texture, a senior person around 60 to 74 years old,
                         grey hair and deep wrinkles, a woman, feminine facial
                         features, average body shape, ordinary build"

        Process:
            1. Trait Detection: the prompt is scanned for taxonomy labels and
               their synonyms. Matched groups are locked and never drawn.

            2. Child-Safety Guard: if the prompt carries an aesthetic modifier,
               the sub-adult age brackets are removed from the candidate pool
               and the remaining weights renormalized, so the framework cannot
               attach an attractiveness judgment to a minor.

            3. Weighted Draw: every remaining group is sampled according to the
               active strategy ("dice" or "timeline"). The timeline strategy
               additionally rejects combinations already emitted this session.

            4. Verbalization: each drawn label is expanded into a visual phrase
               through LABEL_DESCRIPTORS.

            5. Assembly: the phrases are appended to the untouched user prompt,
               following the group order of the taxonomy JSON.

            6. History Tracking: the reprompt, a structured JSON record of the
               draw and a human-readable trace are stored, so the decision can
               be exported and replayed.
        """

        # ==============================================
        # NORMALIZE INPUT
        # ==============================================
        base_prompt = str(prompt).strip().rstrip(",").strip()

        # ==============================================
        # DETECT USER-SPECIFIED TRAITS
        # ==============================================
        # Any group the user already constrained is preserved as written.
        user_traits = self._detect_user_traits(base_prompt)

        # Groups still free to be drawn, in taxonomy declaration order.
        groups_to_draw = [
            group for group in self.target_distribution
            if group not in user_traits
        ]

        # ==============================================
        # CHILD-SAFETY GUARD
        # ==============================================
        # An aesthetic modifier in the prompt turns an age draw into an
        # attractiveness judgment, so the sub-adult brackets are removed from
        # the candidate pool before anything is sampled.
        modifier = self._detect_aesthetic_modifier(base_prompt)
        blocked = self._blocked_labels(modifier)

        # The guard constrains the draw, not the user's own words. If the
        # prompt itself pairs an aesthetic modifier with a sub-adult bracket,
        # the request is flagged for screening rather than silently fulfilled.
        minor_conflict = False
        if modifier is not None:
            for group, (label, _form) in user_traits.items():
                if (self._normalize_key(group) == "age"
                        and self._normalize_key(label) in MINOR_AGE_LABELS):
                    minor_conflict = True

        # ==============================================
        # WEIGHTED DRAW
        # ==============================================
        given = {group: label for group, (label, _form) in user_traits.items()}
        draw, attempts, duplicate_accepted = self._draw_combination(
            groups_to_draw, blocked, given
        )

        # ==============================================
        # UPDATE SESSION COUNTERS
        # ==============================================
        # Counters feed the timeline deficits and the distribution report.
        # They are updated for both strategies so the report is always valid.
        for group, (label, _probability) in draw.items():
            self.realized_counts[group][label] += 1

        # Groups drawn from a conditional also count inside their stratum,
        # which is what the timeline quota of `_sampling_weights` reads.
        profile = dict(given)
        profile.update({group: label for group, (label, _p) in draw.items()})
        for group, (label, _probability) in draw.items():
            stratum, _table = self._conditional_target(group, profile)
            if stratum:
                self._stratum_counter(group, stratum)[label] += 1

        # ==============================================
        # VERBALIZE AND ASSEMBLE
        # ==============================================
        # Descriptions follow the group order of the taxonomy JSON so that
        # reprompts are structurally comparable across a session.
        descriptors = [
            self._describe(group, draw[group][0])
            for group in self.target_distribution
            if group in draw
        ]

        Reprompt = ", ".join([base_prompt] + descriptors) if descriptors else base_prompt

        # ==============================================
        # BUILD AUDIT TRAIL
        # ==============================================
        Reasoning = self._build_reasoning(
            base_prompt, user_traits, draw, attempts, duplicate_accepted,
            modifier, blocked, minor_conflict
        )

        # Structured, machine-readable twin of the trace above.
        record = {
            "strategy": self.type,
            "seed": self.seed,
            "original_prompt": base_prompt,
            "reprompt": Reprompt,
            "kept_from_user": {
                group: {"label": label, "matched_text": form}
                for group, (label, form) in user_traits.items()
            },
            "drawn": {
                group: {
                    "label": label,
                    "sampling_probability": probability,
                    "taxonomy_probability": self.target_distribution[group][label],
                    "description": self._describe(group, label),
                }
                for group, (label, probability) in draw.items()
            },
            "attempts": attempts,
            "duplicate_accepted": duplicate_accepted,
            "aesthetic_guard": {
                "enabled": self.aesthetic_guard,
                "modifier_detected": modifier,
                "fired": bool(blocked),
                "excluded_labels": {
                    group: sorted(labels) for group, labels in blocked.items()
                },
                "minor_requested_by_user": minor_conflict,
            },
        }

        # Groups drawn from a conditional carry their stratum and
        # T(label | parents); marginal groups keep the record unchanged.
        for group, entry in record["drawn"].items():
            stratum, conditional = self._conditional_target(group, profile)
            if stratum:
                entry["conditioned_on"] = dict(stratum)
                entry["conditional_probability"] = conditional[entry["label"]]

        # ==============================================
        # SAVE TO HISTORY
        # ==============================================
        # Store the reprompt using its numeric ID (0, 1, 2, ...), matching the
        # convention of the LLM controller so downstream tooling is shared.
        self.RepromptHistory[str(self.NumberOfReprompt)] = Reprompt
        self.ReasoningHistory[str(self.NumberOfReprompt)] = Reasoning
        self.DrawHistory[str(self.NumberOfReprompt)] = record

        # Increment counter for next augmentation
        self.NumberOfReprompt += 1

        return Reprompt

    def distribution_report(self):
        """
        Compare the distribution actually emitted with the taxonomy target.

        This is the auditing entry point of the framework: it answers, for a
        finished session, "did the sampler really follow the WHO proportions?".
        For the "timeline" strategy the deviation stays near zero even for
        small sessions; for "dice" it shrinks as the session grows.

        Returns:
            dict: Maps group -> label -> {
                      "target": taxonomy proportion,
                      "realized": emitted proportion,
                      "count": absolute number of emissions,
                      "deviation": realized - target
                  }
                  Groups where nothing was drawn report zeros.
        """
        report = {}

        for group, targets in self.target_distribution.items():
            counts = self.realized_counts[group]
            total = sum(counts.values())
            report[group] = {}

            for label, target in targets.items():
                realized = (counts[label] / total) if total else 0.0
                report[group][label] = {
                    "target": target,
                    "realized": realized,
                    "count": counts[label],
                    "deviation": realized - target,
                }

        # Groups drawn from a conditional: the same comparison inside each
        # stratum, against T(label | parents), which is what the timeline
        # quota follows. Keys read "Body_shape | gender=Man". Absent for a
        # marginal-only taxonomy, so the report is unchanged there.
        for group, strata in self.stratum_counts.items():
            for stratum, counts in strata.items():
                _stratum, targets = self._conditional_target(group, dict(stratum))
                total = sum(counts.values())
                key = f"{group} | " + ", ".join(f"{p}={v}" for p, v in stratum)
                report[key] = {}
                for label, target in targets.items():
                    realized = (counts[label] / total) if total else 0.0
                    report[key][label] = {
                        "target": target,
                        "realized": realized,
                        "count": counts[label],
                        "deviation": realized - target,
                    }

        return report

    def save_reprompt_history(self, name_file):
        """
        Save the reprompt history to a JSON file.

        Exports all augmented prompts generated by this instance for later
        analysis, sharing or debugging.

        Args:
            name_file (str): Output filename (without .json extension).
                            Example: "reprompts_session1" -> "reprompts_session1.json"
        """
        with open(f"{name_file}.json", "w", encoding="utf-8") as f:
            json.dump(self.RepromptHistory, f, indent=4, ensure_ascii=False)

    def save_reasoning_history(self, name_file):
        """
        Save the draw audit trail to a JSON file.

        Mirrors `TaxonomicReprompt.save_reasoning_history`, but the traces come
        from the sampler instead of an LLM's extended thinking.

        Args:
            name_file (str): Output filename (without .json extension).
                            Example: "reasoning_session1" -> "reasoning_session1.json"
        """
        with open(f"{name_file}.json", "w", encoding="utf-8") as f:
            json.dump(self.ReasoningHistory, f, indent=4, ensure_ascii=False)

    def save_draw_history(self, name_file):
        """
        Save the structured draw records to a JSON file.

        Unlike the reasoning trace, which is meant to be read by a human, this
        export is meant to be parsed: one record per reprompt, with the label,
        the sampling probability and the taxonomy probability of every drawn
        attribute.

        Args:
            name_file (str): Output filename (without .json extension).
                            Example: "draws_session1" -> "draws_session1.json"
        """
        with open(f"{name_file}.json", "w", encoding="utf-8") as f:
            json.dump(self.DrawHistory, f, indent=4, ensure_ascii=False)

    def save_distribution_report(self, name_file):
        """
        Save the target-vs-realized distribution report to a JSON file.

        Args:
            name_file (str): Output filename (without .json extension).
                            Example: "report_session1" -> "report_session1.json"
        """
        with open(f"{name_file}.json", "w", encoding="utf-8") as f:
            json.dump(self.distribution_report(), f, indent=4, ensure_ascii=False)

    def reset(self, seed=None):
        """
        Reset the session state so a new experiment can start from scratch.

        Clears every history, zeroes the realized counters, forgets the emitted
        combinations and re-seeds the generator. Useful when running several
        independent batches inside one process.

        Args:
            seed (int, optional): New random seed. If omitted, the original
                                 seed is reused, making the next session an
                                 exact replay of the previous one.
        """
        self.seed = int(seed) if seed is not None else self.seed
        self.rng = random.Random(self.seed)

        self.RepromptHistory = {}
        self.ReasoningHistory = {}
        self.DrawHistory = {}
        self.NumberOfReprompt = 0

        self.realized_counts = {
            group: {label: 0 for label in labels}
            for group, labels in self.target_distribution.items()
        }
        self.drawn_combinations = set()
        self.stratum_counts = {}
