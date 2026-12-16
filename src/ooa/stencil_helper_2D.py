import numpy as np

'''
Adapting the stencil helper from driver to work here.
'''

def get_points(h, stencil_method, r_gp):
    if stencil_method == 'diamond':

        points = []

        #width on top starts at 1
        width = 1

        for i in range(0-r_gp, 0+r_gp+1):

            each_side = int((width+1)/2 - 1)
            for j in range(0-each_side, 0+each_side+1):

                points.append((h*j, h*i))

            if i < 0:
                width += 2
            else:
                width -= 2

        return np.array(points)

    elif stencil_method == 'square':

        points = []

        for i in range(0-r_gp, 0+r_gp+1):
            for j in range(0-r_gp, 0+r_gp+1):

                points.append((h*j, h*i))

        return np.array(points)

    elif stencil_method == 'blocky_diamond':
        if r_gp not in (1, 2, 3):
            raise ValueError(f"blocky_diamond stencil not implemented for r_gp: {r_gp}")

        points = []

        for i in range(0 - r_gp, 0 + r_gp + 1):
            for j in range(0 - r_gp, 0 + r_gp + 1):

                isCorner = ((i == 0 - r_gp and j == 0 - r_gp) or
                            (i == 0 + r_gp and j == 0 - r_gp) or
                            (i == 0 - r_gp and j == 0 + r_gp) or
                            (i == 0 + r_gp and j == 0 + r_gp))

                # block diamond with r_gp = 1 is square.
                if r_gp == 1 or not isCorner:
                    points.append((h * j, h * i))

        return points

    elif stencil_method == 'cross':
        points = []

        for i in range(0-r_gp, 0+r_gp+1):
            points.append((0, h*i))  # Vertical line

        for j in range(0-r_gp, 0+r_gp+1):
            if j != 0:  # Avoid duplicating the center point
                points.append((h*j, 0))  # Horizontal line

        return np.array(points)

    else:
        raise ValueError(f"Invalid stencil method: {stencil_method}")
