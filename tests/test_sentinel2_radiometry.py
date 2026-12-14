import numpy as np
import pytest

from senseiv2.inference import sentinel2_radiometry

MTD_WITH_OFFSET = """<?xml version="1.0" encoding="UTF-8"?>
<n1:Level-1C_User_Product xmlns:n1="https://psd-14.sentinel2.eo.esa.int/PSD/User_Product_Level-1C.xsd">
  <n1:General_Info><Product_Image_Characteristics>
    <QUANTIFICATION_VALUE unit="none">10000</QUANTIFICATION_VALUE>
    <Radiometric_Offset_List>
{}
    </Radiometric_Offset_List>
  </Product_Image_Characteristics></n1:General_Info>
</n1:Level-1C_User_Product>
"""
MTD_WITHOUT_OFFSET = """<?xml version="1.0" encoding="UTF-8"?>
<n1:Level-1C_User_Product xmlns:n1="https://psd-14.sentinel2.eo.esa.int/PSD/User_Product_Level-1C.xsd">
  <n1:General_Info><Product_Image_Characteristics>
    <QUANTIFICATION_VALUE unit="none">10000</QUANTIFICATION_VALUE>
  </Product_Image_Characteristics></n1:General_Info>
</n1:Level-1C_User_Product>
"""


def make_safe(tmp_path, name, mtd=None):
    safe = tmp_path / name
    safe.mkdir()
    if mtd is not None:
        (safe / 'MTD_MSIL1C.xml').write_text(mtd)
    return str(safe)


def test_offset_read_from_metadata(tmp_path):
    rows = '\n'.join(f'      <RADIO_ADD_OFFSET band_id="{i}">-1000</RADIO_ADD_OFFSET>' for i in range(13))
    # A tile ID whose second digit is below 4 used to suppress the offset.
    scene = make_safe(tmp_path, 'S2B_MSIL1C_20210806T182919_N0500_R027_T11RLP_20230205T072125.SAFE',
                      MTD_WITH_OFFSET.format(rows))
    quant, offsets = sentinel2_radiometry(scene)
    assert quant == 10000
    np.testing.assert_array_equal(offsets, np.full(13, -1000.))


def test_metadata_without_offset_list(tmp_path):
    # A tile ID whose second digit is 4 or more used to force the offset onto old products.
    scene = make_safe(tmp_path, 'S2B_MSIL1C_20220120T050119_N0301_R119_T44PNB_20220120T065346.SAFE',
                      MTD_WITHOUT_OFFSET)
    quant, offsets = sentinel2_radiometry(scene)
    assert quant == 10000
    np.testing.assert_array_equal(offsets, np.zeros(13))


@pytest.mark.parametrize('name,expected', [
    ('S2B_MSIL1C_20210806T182919_N0500_R027_T11RLP_20230205T072125.SAFE', -1000.),
    ('S2A_MSIL1C_20221026T043901_N0400_R033_T45QWB_20221026T063230.SAFE', -1000.),
    ('S2A_MSIL1C_20190126T073201_N0207_R049_T36KXC_20190126T092650.SAFE', 0.),
    ('S2B_MSIL1C_20220120T050119_N0301_R119_T44PNB_20220120T065346.SAFE', 0.),
])
def test_baseline_from_name_when_metadata_missing(tmp_path, name, expected):
    scene = make_safe(tmp_path, name)
    quant, offsets = sentinel2_radiometry(scene + '/')     # trailing slash must not matter
    assert quant == 10000
    np.testing.assert_array_equal(offsets, np.full(13, expected))


def test_unrecognised_name_warns_and_assumes_no_offset(tmp_path):
    scene = make_safe(tmp_path, 'my_scene.SAFE')
    with pytest.warns(UserWarning):
        quant, offsets = sentinel2_radiometry(scene)
    np.testing.assert_array_equal(offsets, np.zeros(13))
