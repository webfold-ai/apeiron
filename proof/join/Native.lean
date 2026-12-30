
-- Native interpretation of the two total scalar operations emitted by Aeneas.
-- This is a lightweight semantic check, not an import of the Aeneas backend.
namespace NativeCheck
abbrev Std.U64 := UInt64
abbrev Result := Id
def lift {α : Type} (x : α) : Id α := x
def ok {α : Type} (x : α) : Id α := x
def core.num.U64.wrapping_sub (a b : UInt64) := a - b
