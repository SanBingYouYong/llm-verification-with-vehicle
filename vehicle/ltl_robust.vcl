--------------------------------------------------------------------------------
-- Certified output sets for an English -> LTL translator
--
-- For one test sentence: for every encoder input in a box around the
-- sentence's token embeddings (e.g. the hull of each word's synonyms),
-- trie-constrained greedy decoding returns exactly the gold LTL formula.
--
-- The network is the translator under teacher forcing: the decoder is fed
-- the gold prefix, so row t of its output holds the logits that greedy
-- decoding compares at step t. If at every step the gold token beats every
-- other token the formula trie allows there, then by induction on t greedy
-- decoding reproduces the gold formula token by token.
--------------------------------------------------------------------------------

--------------------------------------------------------------------------------
-- Sizes (given per sentence with -p; checked against the datasets)

@parameter
inputLength : Nat       -- tokens in the encoder input

@parameter
outputLength : Nat      -- tokens in the gold formula, including EOS

modelDim = 128          -- embedding size
vocabSize = 196         -- output vocabulary

type Embeddings = Tensor Real [inputLength, modelDim]
type Logits     = Tensor Real [outputLength, vocabSize]
type Token      = Index vocabSize

--------------------------------------------------------------------------------
-- Network: encoder input embeddings -> teacher-forced decoder logits

@network
translator : Embeddings -> Logits

--------------------------------------------------------------------------------
-- The sentence

-- The input region: a box, per embedding coordinate.
@dataset
lower : Embeddings

@dataset
upper : Embeddings

-- The gold formula, one token per decoding step.
@dataset
gold : Vector Token outputLength

-- competitor ! t ! j is 1 if the trie allows token j at step t (after the
-- gold prefix) and j is not the gold token; steps with one allowed token
-- have no competitors. (A 0/1 flag of type Index 2: Bool datasets are not
-- supported, and a Nat dataset in a comparison crashes Vehicle 0.30.)
@dataset
competitor : Vector (Vector (Index 2) vocabSize) outputLength

--------------------------------------------------------------------------------
-- Property

inRegion : Embeddings -> Bool
inRegion x = forall i k . lower ! i ! k <= x ! i ! k <= upper ! i ! k

-- At step t the gold token's logit beats every allowed competitor's.
goldWinsAt : Embeddings -> Index outputLength -> Bool
goldWinsAt x t = forall j . competitor ! t ! j == 1 =>
  translator x ! t ! (gold ! t) > translator x ! t ! j

-- Greedy decoding constrained by the trie outputs the gold formula.
decodesGold : Embeddings -> Bool
decodesGold x = forall t . goldWinsAt x t

@property
certified : Bool
certified = forall x . inRegion x => decodesGold x
