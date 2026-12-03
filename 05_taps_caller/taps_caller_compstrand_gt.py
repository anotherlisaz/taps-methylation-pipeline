#!/usr/bin/env python3
'Shared diploid caller; --snps remains a legacy fixed-reference context patch.'

from caller_common import main


if __name__ == "__main__":
    main(allow_snps=True)
