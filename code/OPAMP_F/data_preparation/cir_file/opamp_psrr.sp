.include "../tech_models/45nm_model.txt"

m1   ibb  ibb  VSS  VSS  nmos w=6.5u  l=1.2u  m=3
m2  net3  ibb  VSS  VSS  nmos w=6u    l=1.2u  m=1
m3  net7  ibb  VSS  VSS  nmos w=2u    l=1.2u  m=9
m4  net1 net1  VSS  VSS  nmos w=0.5u  l=0.45u m=1
m5  net6 net1  VSS  VSS  nmos w=0.5u  l=0.45u m=1
m6  net4 inn   net7 net7 nmos w=6.5u  l=0.7u  m=7
m7  net5 inp   net7 net7 nmos w=6.5u  l=0.7u  m=7
m8  net3 net3  VDD  VDD  pmos w=8.5u  l=1u    m=1
m9  net1 net3  net0 net0 pmos w=8.5u  l=1u    m=8
m10 net6 net3  net9 net9 pmos w=8.5u  l=1u    m=8
m11 net0 net4  VDD  VDD  pmos w=7.5u  l=2u    m=3
m14 net9 net5  VDD  VDD  pmos w=7.5u  l=2u    m=3
m12 net4 net4  VDD  VDD  pmos w=5.5u  l=1u    m=2
m13 net5 net5  VDD  VDD  pmos w=5.5u  l=1u    m=2
Ibias VDD  ibb  4u

.param vcm=0.7

vin in 0 dc=0 ac=0
ein1 inp cm in 0 0.5
ein2 inn cm in 0 -0.5
vcm cm 0 dc=0.6

vindd VDD_dc VDD ac=1
vdd VDD_dc 0 dc=1.2
vss 0 VSS dc=0
CL net6 0 10p

.ac dec 10 1 10G
.plot ac v(net6)


.end
