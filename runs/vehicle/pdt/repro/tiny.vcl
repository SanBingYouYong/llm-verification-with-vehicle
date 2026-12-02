@parameter(infer=True)
n : Nat

@network
f : Tensor Real [n] -> Tensor Real [n]

@dataset
lower : Tensor Real [n]
@dataset
upper : Tensor Real [n]

@property
positive : Bool
positive = forall x . lower <= x <= upper => f x > const 0 [n]
