import os
import xml.etree.ElementTree as ET

def convert_pascal_to_yolo(pascal_dir, output_dir):
    # Create output directory if it doesn't exist
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    # Get list of XML files in Pascal VOC directory
    xml_files = [file for file in os.listdir(pascal_dir) if file.endswith('.xml')]

    # Create classes.txt file
    classes_set = set()
    for xml_file in xml_files:
        xml_path = os.path.join(pascal_dir, xml_file)
        tree = ET.parse(xml_path)
        root = tree.getroot()

        for obj in root.iter('object'):
            obj_name = obj.find('name').text
            classes_set.add(obj_name)

    classes = sorted(list(classes_set))
    classes_path = os.path.join(output_dir, 'classes.txt')
    with open(classes_path, 'w') as f:
        for cls in classes:
            f.write(cls + '\n')

    print('Created classes.txt file.')

    # Convert annotations to YOLO format
    for xml_file in xml_files:
        xml_path = os.path.join(pascal_dir, xml_file)
        tree = ET.parse(xml_path)
        root = tree.getroot()

        # Get image dimensions
        size = root.find('size')
        width = float(size.find('width').text)
        height = float(size.find('height').text)

        # Open output text file
        txt_file = os.path.splitext(xml_file)[0] + '.txt'
        txt_path = os.path.join(output_dir, txt_file)
        with open(txt_path, 'w') as f:
            # Process each object in the XML file
            for obj in root.iter('object'):
                obj_name = obj.find('name').text
                obj_index = classes.index(obj_name)
                bndbox = obj.find('bndbox')
                xmin = float(bndbox.find('xmin').text)
                ymin = float(bndbox.find('ymin').text)
                xmax = float(bndbox.find('xmax').text)
                ymax = float(bndbox.find('ymax').text)

                # Calculate bounding box center and width/height
                x_center = (xmin + xmax) / (2 * width)
                y_center = (ymin + ymax) / (2 * height)
                bbox_width = (xmax - xmin) / width
                bbox_height = (ymax - ymin) / height

                # Write object information in YOLO format with class index
                f.write('{} {:.6f} {:.6f} {:.6f} {:.6f}\n'.format(obj_index, x_center, y_center, bbox_width, bbox_height))

        # print('Converted:', xml_file)

    print('Conversion completed.')

# Provide the path to the Pascal VOC directory and output directory
pascal_dir = r"Dataset\weapon\xml"
output_dir = r"Dataset\weapon\labels"

convert_pascal_to_yolo(pascal_dir, output_dir)