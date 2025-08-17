import pickle
import pprint
from pathlib import Path

def inspect_pickle_file(file_path):
    """
    Safely inspects the contents of a pickle file and prints its structure.
    
    Args:
        file_path (str): Path to the pickle file
    """
    file_path = Path(file_path)
    
    # Verify file exists
    if not file_path.exists():
        print(f"Error: File not found at {file_path}")
        return
    
    # Verify it's a pickle file
    if file_path.suffix.lower() != '.pkl':
        print(f"Warning: File extension is not .pkl ({file_path.suffix})")
    
    try:
        # Safely load the pickle file
        with open(file_path, 'rb') as f:
            data = pickle.load(f)
            
        print(f"\n=== Basic Info ===")
        print(f"File: {file_path}")
        print(f"File size: {file_path.stat().st_size / 1024:.2f} KB")
        print(f"Python type: {type(data)}")
        
        print("\n=== Content Structure ===")
        if isinstance(data, dict):
            print("Dictionary with keys:", list(data.keys()))
            print("\nSample values:")
            for i, (key, value) in enumerate(data.items()):
                if i >= 3:  # Only show first 3 items
                    print(f"... and {len(data)-3} more items")
                    break
                print(f"{key}: {type(value)}")
                pprint.pprint(value, depth=2, width=100, compact=True)
                
        elif isinstance(data, (list, tuple)):
            print(f"Sequence of {len(data)} items")
            print("\nFirst 3 items:")
            for i, item in enumerate(data[:3]):
                print(f"[{i}]: {type(item)}")
                pprint.pprint(item, depth=2, width=100, compact=True)
                
        elif hasattr(data, '__dict__'):  # For custom objects
            print("Object attributes:", vars(data).keys())
            
        else:
            pprint.pprint(data, depth=3, width=100)
            
        # Additional checks for common data structures
        if isinstance(data, dict):
            print("\n=== Dictionary Details ===")
            print(f"Keys: {len(data)}")
            key_types = {type(k) for k in data.keys()}
            print(f"Key types: {key_types}")
            
            value_types = {}
            for v in data.values():
                t = type(v)
                value_types[t] = value_types.get(t, 0) + 1
            print("Value types and counts:")
            for t, count in value_types.items():
                print(f"- {t}: {count}")
                
    except Exception as e:
        print(f"\nError loading pickle file: {e}")
        print("\nThe file may be:")
        print("- Corrupted")
        print("- Created with a different Python version")
        print("- Using unsupported pickle protocol")
        print("- Not actually a pickle file")

if __name__ == "__main__":
    # Example usage - replace with your actual file path
    pickle_file = "result.pkl"
    inspect_pickle_file(pickle_file)