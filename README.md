# Dataset Contents

The following CSV files contain the necessary data to replicate the case study described in the paper **Irusta, E.R., Morales, J.M., "Distributionally Fair Peer-to-Peer Electricity Trading", 2026**.

## Seasons

Two representative days are provided, corresponding to the **summer** and **winter** seasons.

`<season> ::= "summer" | "winter"`

Accordingly, each dataset is available in two versions, one for each season.

## CSV File Description

### `<season>_loads.csv`

The file contains active (`kW`) and reactive (`kVAr`) power profiles of all agents in the energy community, in `15-minute` resolution.

Each column reports:
- `node`
- `agent ID`
- `agent type`

For passive peers, the reported active and reactive power profiles already incorporate:
- the applied export limits
- reactive power control rules

Conversely, for active peers with PV surplus, the reactive power column is left empty for those time intervals in which the peer is exporting power. This is because the reactive power of active sellers is not fixed in advance and is instead a variable to be determined later by the optimization model.

### `<season>_bids.csv`

The file contains the bids (`euro/kWh`) of active peers.

- For selling peers, it represents their minimum acceptable price.
- For buying peers, it represents their maximum willingness to pay.

Each column reports:
- `node`
- `agent ID`
- `agent type`

### `<season>_inverters.csv`

The file contains inverters’ apparent power rating (`kVA`) for agents equipped with PV.

Each column reports:
- `node`
- `agent ID`
- `agent type`

## Column Name Definition

Column names follow a general structure that identifies, in order:
1. the network connection point
2. the agent ID
3. the agent type (`passive` or `active`)
4. the quantity reported in the column

`<column-name> ::= "N" <node> "_ID" <agent-number> "_" <type> "_" <information>`

where:

- `<node> ::= <positive-integer>`
- `<agent-number> ::= <positive-integer>`
- `<type> ::= "P" | "A"`
- `<information> ::= "P(kW)" | "Q(kVAr)" | "bid(euro/kWh)" | "S(kVA)"`

## Example

`N2_ID4_A_P(kW)`

This refers to the active power profile of active peer `4` connected at node `2`.