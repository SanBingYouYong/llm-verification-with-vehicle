-- Vehicle 0.30.0: a Nat dataset compared with a literal crashes `vehicle compile queries` / `vehicle verify`:
--   Error: ill-typed Nat expression: 0 [  ]
--   developerError, called at src/Vehicle/Compile/Normalise/TypedValue.hs:218:8
-- Same with `>= 1`, and with the dataset stored as uint8 or int32 IDX. Declaring the dataset as
-- `Vector (Index 2) 2` instead works.
@network
f : Tensor Real [2] -> Tensor Real [1]

@dataset
flag : Vector Nat 2

@property
p : Bool
p = forall x . (forall i . 0 <= x ! i <= 1) => (flag ! 0 == 1 => f x ! 0 >= -1000)
