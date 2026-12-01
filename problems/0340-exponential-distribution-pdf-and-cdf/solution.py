import numpy as np

def exponential_distribution(x: list, lam: float) -> dict:
    """
    Compute exponential distribution properties.
    
    Args:
        x: Points at which to evaluate PDF and CDF
        lam: Rate parameter (lambda) of the distribution
        
    Returns:
        Dictionary with 'pdf', 'cdf', 'mean', and 'variance' keys
    """
    if lam <= 0:
        return {
            'pdf': None,
            'cdf': None,
            'mean': None,
            'variance': None
        }
    pdf_list = []
    cdf_list = []
    for l in x:
        if l < 0:
            pdf_list.append(0.0)
            cdf_list.append(0.0)
        else:
            pdf_list.append(round(float(lam * np.exp(-lam * l)), 4))
            cdf_list.append(round(float(1.0 - np.exp(-lam * l)), 4))
    mean = round(1.0 / lam, 4)
    var = round(1.0 / lam**2, 4)
    return {
        'pdf': pdf_list,
        'cdf': cdf_list,
        'mean': mean,
        'variance': var
    }
    
