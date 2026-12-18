* ACST Miller OTA AC/DC Analysis
.lib "{{include}}" tt

.param param_w1={{w1}}
.param param_l1={{l1}}
.param param_w2={{w2}}
.param param_l2={{l2}}
.param param_w3={{w3}}
.param param_l3={{l3}}
.param param_w4={{w4}}
.param param_l4={{l4}}
.param param_w6={{w6}}
.param param_l6={{l6}}
.param param_w7={{w7}}
.param param_l7={{l7}}

.param cc={{cc}}
.param ibias={{ib}}

.param vdd=1.8
.param vcm=0.9
.param cload=10p

.subckt AcstMillerOpamp ibias_node inp inn out sourceNmos sourcePmos
m1 ibias_node ibias_node sourceNmos sourceNmos nmos1_int L={param_l1} W={param_w1}
m2 FirstStageYout1 FirstStageYout1 sourcePmos sourcePmos pmos1_int L={param_l2} W={param_w2}
m3 out ibias_node sourceNmos sourceNmos nmos1_int L={param_l3} W={param_w3}
m4 outFirstStage inp FirstStageYsourceTransconductance FirstStageYsourceTransconductance nmos1_int L={param_l4} W={param_w4}
m5 FirstStageYout1 inn FirstStageYsourceTransconductance FirstStageYsourceTransconductance nmos1_int L={param_l4} W={param_w4}
m6 FirstStageYsourceTransconductance ibias_node sourceNmos sourceNmos nmos1_int L={param_l6} W={param_w6}
m7 out outFirstStage sourcePmos sourcePmos pmos1_int L={param_l7} W={param_w7}
m8 outFirstStage FirstStageYout1 sourcePmos sourcePmos pmos1_int L={param_l2} W={param_w2}
c1 outFirstStage out {cc}
.ends

XOpAmp net24 inp inn out 0 vdd! AcstMillerOpamp

Ibias vdd! net24 DC {ibias}
Vdd vdd! 0 DC {vdd}
Vcm net21 0 DC {vcm}
L1 out inn 1G
C1 inn net21 1G
Vtest inp net21 DC 0 AC 1

Cl out 0 {cload}

.control
set wr_singlescale
set wr_vecnames
ac dec 10 1 10G
wrdata {{ac}} v(out)
dc Vtest -0.1 0.1 0.01
wrdata {{dc}} i(Vdd)
.endc
.end
