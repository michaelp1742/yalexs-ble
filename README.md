# Yale Access BLE

<p align="center">
  <a href="https://github.com/bdraco/yalexs-ble/actions?query=workflow%3ACI">
    <img src="https://img.shields.io/github/actions/workflow/status/bdraco/yalexs-ble/ci.yml?branch=main&label=CI&logo=github&style=flat-square" alt="CI Status" >
  </a>
  <a href="https://codecov.io/gh/bdraco/yalexs-ble">
    <img src="https://img.shields.io/codecov/c/github/bdraco/yalexs-ble.svg?logo=codecov&logoColor=fff&style=flat-square" alt="Test coverage percentage">
  </a>
</p>
<p align="center">
  <a href="https://python-poetry.org/">
    <img src="https://img.shields.io/badge/packaging-poetry-299bd7?style=flat-square&logo=data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAA4AAAASCAYAAABrXO8xAAAACXBIWXMAAAsTAAALEwEAmpwYAAAAAXNSR0IArs4c6QAAAARnQU1BAACxjwv8YQUAAAJJSURBVHgBfZLPa1NBEMe/s7tNXoxW1KJQKaUHkXhQvHgW6UHQQ09CBS/6V3hKc/AP8CqCrUcpmop3Cx48eDB4yEECjVQrlZb80CRN8t6OM/teagVxYZi38+Yz853dJbzoMV3MM8cJUcLMSUKIE8AzQ2PieZzFxEJOHMOgMQQ+dUgSAckNXhapU/NMhDSWLs1B24A8sO1xrN4NECkcAC9ASkiIJc6k5TRiUDPhnyMMdhKc+Zx19l6SgyeW76BEONY9exVQMzKExGKwwPsCzza7KGSSWRWEQhyEaDXp6ZHEr416ygbiKYOd7TEWvvcQIeusHYMJGhTwF9y7sGnSwaWyFAiyoxzqW0PM/RjghPxF2pWReAowTEXnDh0xgcLs8l2YQmOrj3N7ByiqEoH0cARs4u78WgAVkoEDIDoOi3AkcLOHU60RIg5wC4ZuTC7FaHKQm8Hq1fQuSOBvX/sodmNJSB5geaF5CPIkUeecdMxieoRO5jz9bheL6/tXjrwCyX/UYBUcjCaWHljx1xiX6z9xEjkYAzbGVnB8pvLmyXm9ep+W8CmsSHQQY77Zx1zboxAV0w7ybMhQmfqdmmw3nEp1I0Z+FGO6M8LZdoyZnuzzBdjISicKRnpxzI9fPb+0oYXsNdyi+d3h9bm9MWYHFtPeIZfLwzmFDKy1ai3p+PDls1Llz4yyFpferxjnyjJDSEy9CaCx5m2cJPerq6Xm34eTrZt3PqxYO1XOwDYZrFlH1fWnpU38Y9HRze3lj0vOujZcXKuuXm3jP+s3KbZVra7y2EAAAAAASUVORK5CYII=" alt="Poetry">
  </a>
  <a href="https://github.com/ambv/black">
    <img src="https://img.shields.io/badge/code%20style-black-000000.svg?style=flat-square" alt="black">
  </a>
  <a href="https://github.com/pre-commit/pre-commit">
    <img src="https://img.shields.io/badge/pre--commit-enabled-brightgreen?logo=pre-commit&logoColor=white&style=flat-square" alt="pre-commit">
  </a>
</p>
<p align="center">
  <a href="https://pypi.org/project/yalexs-ble/">
    <img src="https://img.shields.io/pypi/v/yalexs-ble.svg?logo=python&logoColor=fff&style=flat-square" alt="PyPI Version">
  </a>
  <img src="https://img.shields.io/pypi/pyversions/yalexs-ble.svg?style=flat-square&logo=python&amp;logoColor=fff" alt="Supported Python versions">
  <img src="https://img.shields.io/pypi/l/yalexs-ble.svg?style=flat-square" alt="License">
</p>

Bluetooth control of Yale and August locks

## Open pull requests merged on this branch

This branch is yalexs-ble 10.0.0 (`0e2ad946`) with the open pull requests below merged one at a time in this order, and the test suite passed on Python 3.13 after each merge. After the last merge, pre-commit on every file and the test suite on Python 3.11 to 3.15 also passed.

1. [#443](https://github.com/Yale-Libs/yalexs-ble/pull/443) fix: freshly encrypt each retried write. Based on `main`. Merge commit `01cfa41e`.
2. [#444](https://github.com/Yale-Libs/yalexs-ble/pull/444) fix: log a failed connect attempt at debug. Based on `main`. Merge commit `ba03d9e5`.
3. [#426](https://github.com/Yale-Libs/yalexs-ble/pull/426) feat!: drain the activity log in a task of its own. Based on `main`. Merge commit `18db4406`.
4. [#445](https://github.com/Yale-Libs/yalexs-ble/pull/445) fix: keep a failed disconnect or a stop from failing a call or the next connect. Based on [#426](https://github.com/Yale-Libs/yalexs-ble/pull/426) and [#443](https://github.com/Yale-Libs/yalexs-ble/pull/443). Merge commit `cae9676a`.
5. [#427](https://github.com/Yale-Libs/yalexs-ble/pull/427) feat!: remove the auto-lock API and the setting read behind it. Based on `main`. Merge commit `90c708a4`.
6. [#428](https://github.com/Yale-Libs/yalexs-ble/pull/428) feat: add the parameter ioctls, get_parameter and set_parameter. Based on [#427](https://github.com/Yale-Libs/yalexs-ble/pull/427). Merge commit `a93ecdfe`.
7. [#442](https://github.com/Yale-Libs/yalexs-ble/pull/442) feat: add get_unity_parameter and set_unity_parameter. Based on [#428](https://github.com/Yale-Libs/yalexs-ble/pull/428). Merge commit `e8fadbfa`.
8. [#438](https://github.com/Yale-Libs/yalexs-ble/pull/438) feat: add get_status, a status poll for the lock's clock and the other status types. Based on `main`. Merge commit `8a310d78`.
9. [#439](https://github.com/Yale-Libs/yalexs-ble/pull/439) feat: add sync_rtc, set_rtc and set_timezone_info, the clock and time zone writes. Based on [#438](https://github.com/Yale-Libs/yalexs-ble/pull/438). Merge commit `8cd8921b`.
10. [#447](https://github.com/Yale-Libs/yalexs-ble/pull/447) feat: add clear_log, and clear an activity log too large to read. Based on [#426](https://github.com/Yale-Libs/yalexs-ble/pull/426). Merge commit `7cf95c8c`.
11. [#449](https://github.com/Yale-Libs/yalexs-ble/pull/449) feat!: send no command after a stop, and raise typed errors for a stopped PushLock. Based on [#438](https://github.com/Yale-Libs/yalexs-ble/pull/438) and [#443](https://github.com/Yale-Libs/yalexs-ble/pull/443). Merge commit `2765c701`.

Merges 4 to 11 resolve conflicts between these pull requests, and some of them also change code outside the conflicts where one pull request's change affects another's code. The message of each of these merge commits has one line for each file with a conflict, saying what the merge did in that file.

## Installation

Install this via pip (or your favourite package manager):

`pip install yalexs-ble`

## Fork history

Thanks to:

https://github.com/Friendly0Fire/augustpy
https://github.com/terrcin/augustctl
https://github.com/ethitter/augustctl
https://github.com/robson83/augustctl

## Contributors ✨

Thanks goes to these wonderful people ([emoji key](https://allcontributors.org/docs/en/emoji-key)):

<!-- prettier-ignore-start -->
<!-- ALL-CONTRIBUTORS-LIST:START - Do not remove or modify this section -->
<!-- markdownlint-disable -->
<!-- markdownlint-enable -->
<!-- ALL-CONTRIBUTORS-LIST:END -->
<!-- prettier-ignore-end -->

This project follows the [all-contributors](https://github.com/all-contributors/all-contributors) specification. Contributions of any kind welcome!

## Credits

This package was created with
[Cookiecutter](https://github.com/audreyr/cookiecutter) and the
[browniebroke/cookiecutter-pypackage](https://github.com/browniebroke/cookiecutter-pypackage)
project template.
