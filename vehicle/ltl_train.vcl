--------------------------------------------------------------------------------
-- Synonym-box robustness of a teacher-forced English -> LTL translator,
-- stated in a training-friendly (batched) form for Vehicle property-driven training.
--
-- One call of the loss covers a batch of n sentences. For sentence b the encoder input
-- embeddings x ! b (le positions, d dims; padding included) range over the synonym box
-- [lower ! b, upper ! b] (zero width at padding and at tokens without a synonym class).
-- The decoder is teacher-forced on the gold formula prefix, so all ld decoding steps are
-- checked at once.
--------------------------------------------------------------------------------

@parameter(infer=True)
n : Nat
@parameter(infer=True)
le : Nat
@parameter(infer=True)
d : Nat
@parameter(infer=True)
ld : Nat
@parameter(infer=True)
v : Nat

type Embeddings = Tensor Real [n, le, d]
type Margins = Tensor Real [n, ld, v]

-- The teacher-forced MiniT5 with its output layer folded into margin rows (as in the
-- verifier's StepMargins): margins x ! b ! t ! j = logit[t, gold_t] - logit[t, j] for
-- sentence b at decoding step t, with the gold prefix of sentence b as decoder input.
@network
translator : Embeddings -> Margins

-- Synonym boxes, one per sentence.
@dataset
lower : Embeddings
@dataset
upper : Embeddings

-- competitor ! b ! t ! j = 1 if token j is allowed by the formula trie after the gold prefix
-- of sentence b at step t and j is not the gold token (a real decoding step), else 0.
@dataset
competitor : Margins

-- slack = 1 - competitor: entries that are not competitors are given margin 1 (true).
@dataset
slack : Margins

-- Required margin (0 = the property itself; > 0 asks for a safety gap when training).
@parameter
delta : Real

inBox : Embeddings -> Bool
inBox x = lower <= x <= upper

-- Constrained greedy decoding (teacher-forced) returns the gold formula: at every step
-- the gold token beats every trie-allowed competitor.
decodesGold : Embeddings -> Bool
decodesGold x = competitor * (translator x - const delta [n, ld, v]) + slack > const 0 [n, ld, v]

@property
synonymRobust : Bool
synonymRobust = forall x . inBox x => decodesGold x
