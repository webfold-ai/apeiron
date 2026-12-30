---------------------------- MODULE SemiJoin ----------------------------
EXTENDS Naturals, Sequences, FiniteSets
CONSTANTS Keys, Modulus, Width, MaxBuild, MaxProbe
VARIABLES build, phase, probes, hits
vars == <<build, phase, probes, hits>>
Members(s) == {s[i] : i \in DOMAIN s}
First == IF Len(build) = 0 THEN 0 ELSE build[1]
Run == /\ First + Len(build) <= Modulus
       /\ \A i \in DOMAIN build : build[i] = First + i - 1
Lo == IF Len(build) = 0 THEN 0 ELSE
        CHOOSE x \in Members(build) : \A y \in Members(build) : x <= y
Hi == IF Len(build) = 0 THEN 0 ELSE
        CHOOSE x \in Members(build) : \A y \in Members(build) : y <= x
Offset(x) == (x + Modulus - Lo) % Modulus
Last == (Hi - Lo) \div Width
Bits(j) == {Offset(x) % Width : x \in
             {k \in Members(build) : Offset(k) \div Width = j}}
Has(x) == IF Run THEN (x + Modulus - First) % Modulus < Len(build)
          ELSE IF Last < Len(build)
          THEN /\ Offset(x) \div Width <= Last
               /\ Offset(x) % Width \in Bits(Offset(x) \div Width)
          ELSE x \in Members(build)
Init == /\ build = <<>> /\ probes = <<>> /\ hits = 0 /\ phase = 0
Next == \/ /\ phase = 0 /\ Len(build) < MaxBuild
           /\ \E k \in Keys : build' = Append(build,k)
           /\ UNCHANGED <<probes,hits,phase>>
        \/ /\ phase = 0 /\ phase' = 1 /\ UNCHANGED <<build,probes,hits>>
        \/ /\ phase = 1 /\ Len(probes) < MaxProbe
           /\ \E k \in Keys : /\ probes' = Append(probes,k)
                              /\ hits' = hits + (IF Has(k) THEN 1 ELSE 0)
           /\ UNCHANGED <<build,phase>>
        \/ /\ phase = 1 /\ Len(probes) = MaxProbe /\ UNCHANGED vars
Membership == phase = 0 \/ (\A x \in 0..(Modulus-1) : Has(x) = (x \in Members(build)))
Count == hits = Cardinality({i \in DOMAIN probes : probes[i] \in Members(build)})
=============================================================================
