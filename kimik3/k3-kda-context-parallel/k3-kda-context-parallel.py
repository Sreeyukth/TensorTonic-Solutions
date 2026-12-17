import torch
def kda_context_parallel(
transition_matrices: torch.Tensor,
local_contributions: torch.Tensor,
initial_state: torch.Tensor) -> dict[str, torch.Tensor]:
    incoming_states=[]
    outgoing_states=[]
    state=initial_state
    for i in range(transition_matrices.shape[0]):
        incoming_states.append(state)
        state = transition_matrices[i] @ state + local_contributions[i]
        outgoing_states.append(state)
    return {
    "incoming_states": torch.stack(incoming_states),
    "outgoing_states": torch.stack(outgoing_states),
    "final_state": state
}    
    
    """
    Returns a dictionary containing incoming states, outgoing states, and the final global state.
    """
    pass