"""Boolean optional flags for Python 3.8 and newer."""
import argparse


class BooleanOptionalAction(argparse.Action):
    def __init__(self, option_strings, dest, default=None, **kwargs):
        options = []
        for option in option_strings:
            options.append(option)
            if option.startswith('--'):
                options.append('--no-' + option[2:])
        super().__init__(option_strings=options, dest=dest, nargs=0, default=default, **kwargs)

    def __call__(self, parser, namespace, values, option_string=None):
        setattr(namespace, self.dest, not option_string.startswith('--no-'))
